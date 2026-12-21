"""The journal an agent process continues a stored session in, on this host."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, override
from uuid import UUID, uuid4

import logging
import os
import re
import threading

from trackinizer.client.conversation import read_part
from trackinizer.client.errors import ClientError
from trackinizer.lib.userdirs import state_dir
from trackinizer.sagent.journal.jsonl import (
    JournalInUseError,
    JsonlJournal,
    record_line,
)
from trackinizer.sagent.journal.types import (
    AssistantMessage,
    BashResult,
    ContextState,
    SessionContext,
    SessionRecord,
    SystemMessage,
    Thinking,
    TokenUsage,
    ToolCall,
    ToolMessage,
    UncategorizedRecord,
    UserMessage,
)
from trackinizer.sagent.scripts.convert_session import sagent
from trackinizer.types.session_records import SessionRecordRow
from trackinizer.wire.wire_session_ir import PartBody, RecordBody
from treekle import PlainTree, immutable

import pytest

from knowop.agent import resume
from knowop.agent.errors import LossyConversionError, NotResumableError
from knowop.agent.resume import JournalChoice, RestoredAgent, session_journal
from knowop.agent.truncate import NOTE


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from trackinizer.client.conversation import PartReader


_SESSION_ID: Final = UUID(int=42)


@dataclass(slots=True, kw_only=True)
class _Stored:
    """A session's parts as the server stores them, each under the name it was sent."""

    parts: dict[int, tuple[str, str, list[SessionRecord]]] = field(
        default_factory=dict[int, tuple[str, str, list[SessionRecord]]],
    )
    asked: list[tuple[UUID, int, bool]] = field(
        default_factory=list[tuple[UUID, int, bool]],
    )
    """Each read of a part's records: the session, the part, and ``plaintext_only``."""

    def listed(self) -> list[PartBody]:
        return [
            PartBody(part=number, name=name, format=fmt, records=len(records))
            for number, (name, fmt, records) in self.parts.items()
        ]

    def read_session_parts(self, session_id: UUID) -> list[PartBody]:
        del session_id
        return self.listed()

    def read_session_records(
        self,
        session_id: UUID,
        *,
        part: int = 0,
        plaintext_only: bool = False,
    ) -> list[RecordBody]:
        self.asked.append((session_id, part, plaintext_only))
        return [
            RecordBody.of(
                SessionRecordRow.of(
                    session_id=session_id,
                    part=part,
                    idx=idx,
                    record=record,
                ),
            )
            for idx, record in enumerate(self.parts[part][2])
        ]

    def get(self, path: str, *, timeout: float | None = None) -> PlainTree:
        del timeout
        raise AssertionError(f"a session with no running agent reads no row: {path}")


@dataclass(slots=True, kw_only=True)
class _Meeting(_Stored):
    """A session whose parts are each read only while another is, counting how many are."""

    both: threading.Barrier = field(
        default_factory=lambda: threading.Barrier(2, timeout=5),
    )
    lock: threading.Lock = field(default_factory=threading.Lock)
    reading: int = 0
    most: int = 0
    """The most reads that ran at once."""

    @override
    def read_session_records(
        self,
        session_id: UUID,
        *,
        part: int = 0,
        plaintext_only: bool = False,
    ) -> list[RecordBody]:
        with self.lock:
            self.reading += 1
            self.most = max(self.most, self.reading)
        _ = self.both.wait()
        # Held a moment, so reads past the cap would overlap these.
        _ = threading.Event().wait(0.01)
        with self.lock:
            self.reading -= 1
        return _Stored.read_session_records(
            self,
            session_id,
            part=part,
            plaintext_only=plaintext_only,
        )


@dataclass(slots=True, kw_only=True)
class _Tree:
    """Sessions as the server stores them, each with the sessions spawned below it."""

    sessions: dict[UUID, _Stored]
    below: dict[UUID, list[UUID]] = field(default_factory=dict[UUID, list[UUID]])
    """The sessions linked ``produced_by`` each, an agent's or a fork's."""

    refused: bool = False
    """Whether a read of a session's row is refused."""

    rows: list[UUID] = field(default_factory=list[UUID])
    """Each session whose row was read."""

    unnamed: frozenset[UUID] = frozenset()
    """The sessions whose ``cli_session_id`` is unset, as a copy made before copies
    kept it."""

    def read_session_parts(self, session_id: UUID) -> list[PartBody]:
        return self.sessions[session_id].listed()

    def read_session_records(
        self,
        session_id: UUID,
        *,
        part: int = 0,
        plaintext_only: bool = False,
    ) -> list[RecordBody]:
        return self.sessions[session_id].read_session_records(
            session_id,
            part=part,
            plaintext_only=plaintext_only,
        )

    def get(self, path: str, *, timeout: float | None = None) -> PlainTree:
        assert timeout is None
        session = UUID(path.removeprefix("/api/web/get/"))
        self.rows.append(session)
        if self.refused:
            raise ClientError("GET -> 503", status_code=503)
        if session not in self.below:
            # The server lists no link of a kind nothing made.
            return {"self": {"id": str(session)}, "backlinks": dict[str, PlainTree]()}
        # First, a row of another kind made from it: no session of an agent's.
        links: list[PlainTree] = [
            {"id": str(uuid4()), "kind": "Issue", "note": None},
            *(
                {
                    "id": str(each),
                    "kind": "AgentSession",
                    "note": "agent",
                    "cli_session_id": None if each in self.unnamed else _cli(each),
                }
                for each in self.below[session]
            ),
        ]
        return {"self": {"id": str(session)}, "backlinks": {"produced_by": links}}


def _journal_here(folder: str, *records: SessionRecord) -> Path:
    """Write ``records`` as a journal this host holds in the session's ``folder``."""
    path = (
        state_dir()
        / "rekursiv-ai"
        / "knowop"
        / "journals"
        / str(_SESSION_ID)
        / folder
        / "session.jsonl"
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"".join(record_line(record) for record in records))
    return path


def _journal_lines(path: Path) -> list[SessionRecord]:
    with path.open(encoding="utf-8") as handle:
        return [
            r for r in sagent.normalize(handle) if not isinstance(r, SessionContext)
        ]


_SAID: Final = (UserMessage(content="hi"), AssistantMessage(content="hello"))


class TestTheJournalAProcessWrites:
    """``session_journal``: the journal an agent process writes, and where it uploads."""

    def test_a_session_with_no_parts_gets_a_new_folder_and_an_empty_journal(
        self,
    ) -> None:
        choice = session_journal(_SESSION_ID, [], client=_Stored(), lossy=False)

        folder = choice.path.parent
        assert choice.path.name == "session.jsonl"
        assert (
            folder.parent
            == state_dir() / "rekursiv-ai" / "knowop" / "journals" / str(_SESSION_ID)
        )
        assert UUID(hex=folder.name).hex == folder.name
        assert choice == JournalChoice(
            path=choice.path,
            part=f"{folder.name}.jsonl",
            start=0,
            restored=False,
        )

    def test_a_session_with_no_parts_continues_the_newest_journal_this_host_wrote(
        self,
    ) -> None:
        """Its first upload never landed: a new folder would leave its records behind."""
        # The older sorts last by name: only its time says which is newer.
        older = _journal_here("f" * 32, _SAID[0])
        newer = _journal_here("0" * 32, *_SAID)
        os.utime(older, (1, 1))
        # Another session's journal, however new, is in that session's folder.
        elsewhere = (
            state_dir()
            / "rekursiv-ai"
            / "knowop"
            / "journals"
            / str(UUID(int=7))
            / uuid4().hex
        )
        elsewhere.mkdir(parents=True)
        (elsewhere / "session.jsonl").write_bytes(record_line(_SAID[1]))

        choice = session_journal(_SESSION_ID, [], client=_Stored(), lossy=False)

        assert choice == JournalChoice(
            path=newer,
            part=f"{newer.parent.name}.jsonl",
            start=0,
            restored=False,
        )

    @pytest.mark.parametrize(
        "unstored",
        [(), (UserMessage(content="not yet stored"),)],
        ids=["all-stored", "one-not-yet-stored"],
    )
    def test_this_hosts_journal_of_the_last_part_is_continued_where_it_was_stored(
        self,
        unstored: tuple[SessionRecord, ...],
    ) -> None:
        folder = uuid4().hex
        path = _journal_here(folder, *_SAID, *unstored)
        stored = _Stored(parts={0: (f"{folder}.jsonl", "sagent", list(_SAID))})

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
        )

        assert choice == JournalChoice(
            path=path,
            part=f"{folder}.jsonl",
            start=2,
            restored=False,
        )

    @pytest.mark.parametrize(
        "case",
        ["no-such-folder", "a-newer-part-elsewhere", "a-shorter-journal", "a-bad-name"],
    )
    def test_anything_else_is_restored_from_the_stored_parts(self, case: str) -> None:
        here = uuid4().hex
        parts: dict[int, tuple[str, str, list[SessionRecord]]] = {
            0: (f"{here}.jsonl", "sagent", [_SAID[0]]),
        }
        if case == "a-newer-part-elsewhere":
            _ = _journal_here(here, _SAID[0])
            parts[1] = (f"{uuid4().hex}.jsonl", "sagent", [_SAID[1]])
        elif case == "a-shorter-journal":
            _ = _journal_here(here)
        elif case == "a-bad-name":
            # Whole, where the name's ``..`` would reach: outside the session's folder.
            journals = state_dir() / "rekursiv-ai" / "knowop" / "journals"
            (journals / str(_SESSION_ID)).mkdir(parents=True)
            beside = journals / here
            beside.mkdir()
            (beside / "session.jsonl").write_bytes(record_line(_SAID[0]))
            parts = {0: (f"../{here}.jsonl", "sagent", [_SAID[0]])}
        stored = _Stored(parts=parts)

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
        )

        assert choice.restored
        assert (
            choice.path.parent.parent
            == state_dir() / "rekursiv-ai" / "knowop" / "journals" / str(_SESSION_ID)
        )
        assert choice.path.parent.name != here
        assert choice.part == f"{choice.path.parent.name}.jsonl"
        assert choice.start == len(choice.path.read_bytes().splitlines())
        wanted = [r for _, _, records in parts.values() for r in records]
        assert [_text(r) for r in _journal_lines(choice.path)] == [
            _text(r) for r in wanted
        ]

    def test_a_restore_keeps_each_seal_and_drops_what_restarts_a_child(self) -> None:
        sealed = Thinking(content="why", encrypted="c2VhbGVk")
        child = UncategorizedRecord(
            kind="persistent_agent",
            payload=immutable({"label": "Agent.1", "standing": "child:Agent.1"}),
        )
        watcher = UncategorizedRecord(
            kind="watcher",
            payload=immutable({"label": "watcher", "standing": "watch:watcher"}),
        )
        stored = _Stored(
            parts={0: (f"{uuid4().hex}.jsonl", "sagent", [sealed, child, watcher])},
        )

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
        )

        assert _journal_lines(choice.path) == [sealed]
        # With the ciphertext, which only a replay reads.
        assert stored.asked == [(_SESSION_ID, 0, False)]

    def test_a_part_whose_seals_do_not_line_up_is_refused(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A seal paired with the wrong record would replay reasoning out of place."""
        stored = _Stored(parts={0: (f"{uuid4().hex}.jsonl", "sagent", list(_SAID))})
        monkeypatch.setattr(resume, "read_part", _one_seal_short)

        with pytest.raises(ValueError, match="zip"):
            _ = session_journal(
                _SESSION_ID,
                stored.listed(),
                client=stored,
                lossy=False,
            )

    def test_every_native_part_restores_as_stored_whichever_cli_wrote_it(self) -> None:
        """The records are provider-neutral: sagent reads its turns from them as stored."""
        claude: list[SessionRecord] = [
            UserMessage(content="read it"),
            Thinking(content="read", encrypted="c2ln", extra=_asked("a")),
            TokenUsage(info=immutable({"output_tokens": 1})),
            _call("1", "a"),
            UncategorizedRecord(kind="queue-operation", payload=immutable({})),
            _result("1"),
            ContextState(kind="queued_command", content="a report"),
        ]
        codex: list[SessionRecord] = [AssistantMessage(content="from codex")]
        stored = _Stored(
            parts={
                0: (f"{uuid4().hex}.jsonl", "sagent", list(_SAID)),
                1: ("c.jsonl", "claude", claude),
                2: ("rollout-1.jsonl", "codex", codex),
            },
        )

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
        )

        assert _journal_lines(choice.path) == [*_SAID, *claude, *codex]

    def test_a_session_s_parts_are_read_together_and_restored_in_order(self) -> None:
        """One by one they keep the person waiting; all at once they outrun the pool."""
        said = [UserMessage(content=str(part)) for part in range(10)]
        stored = _Meeting(
            parts={
                part: (f"{uuid4().hex}.jsonl", "sagent", [each])
                for part, each in enumerate(said)
            },
        )

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
        )

        assert _journal_lines(choice.path) == said
        assert stored.most <= 4

    def test_a_part_with_no_format_is_left_out(self) -> None:
        notes: list[SessionRecord] = [SystemMessage(content="/effort high")]
        stored = _Stored(
            parts={
                0: ("prompts-1", "", notes),
                1: (f"{uuid4().hex}.jsonl", "sagent", list(_SAID)),
            },
        )

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
        )

        assert _journal_lines(choice.path) == list(_SAID)
        assert [part for _, part, _ in stored.asked] == [1]

    def test_a_session_of_only_parts_with_no_format_is_refused(self) -> None:
        notes: list[SessionRecord] = [SystemMessage(content="/effort high")]
        stored = _Stored(parts={0: ("prompts-1", "", notes)})

        with pytest.raises(
            NotResumableError,
            match=_whole(
                f"session {_SESSION_ID} holds no part with a native format, so there "
                "is no conversation to continue; it stays readable",
            ),
        ):
            _ = session_journal(
                _SESSION_ID,
                stored.listed(),
                client=stored,
                lossy=False,
            )

    def test_a_cut_record_restores_only_when_a_loss_is_accepted(self) -> None:
        cut = ToolMessage(
            call_id="c",
            state="done",
            result=BashResult(command=("ls",)),
            extra=immutable({NOTE: {"omitted_bytes": 1}}),
        )
        stored = _Stored(parts={0: (f"{uuid4().hex}.jsonl", "sagent", [cut])})

        with pytest.raises(
            LossyConversionError,
            match=_whole(
                f"1 record(s) of session {_SESSION_ID} were truncated at capture to "
                "fit an upload",
            ),
        ):
            _ = session_journal(
                _SESSION_ID,
                stored.listed(),
                client=stored,
                lossy=False,
            )
        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=True,
        )

        [restored] = _journal_lines(choice.path)
        assert restored == ToolMessage(
            call_id="c",
            state="done",
            result=BashResult(command=("ls",)),
        )


@pytest.mark.asyncio
async def test_an_unstored_journal_a_live_process_holds_is_refused_to_a_second() -> (
    None
):
    """Two processes for one session cannot both continue the journal it reuses."""
    held = _journal_here(uuid4().hex, *_SAID)
    choice = session_journal(_SESSION_ID, [], client=_Stored(), lossy=False)

    async with JsonlJournal(choice.path):
        with pytest.raises(JournalInUseError):
            async with JsonlJournal(choice.path):
                pass

    assert choice.path == held


def _running(kind: str, label: str, journal: str) -> UncategorizedRecord:
    """Return the record sagent stands an agent's restart on, in its spawner's journal."""
    key = f"agent:{label}" if kind == "persistent_agent" else f"watcher:{label}"
    return UncategorizedRecord(
        kind=kind,
        payload=immutable({"label": label, "journal": journal, "standing": key}),
    )


def _warned(caplog: pytest.LogCaptureFixture) -> list[tuple[object, ...]]:
    """Return what each warning names: each agent or session, and each error's type."""
    return [
        tuple(
            each if isinstance(each, str | UUID) else type(each)
            for each in record.args or ()
        )
        for record in caplog.records
    ]


def _cli(session: UUID) -> str:
    """Return the ``cli_session_id`` ``_Tree`` lists a session under."""
    return f"root/{session}"


def _elsewhere(*folders: str) -> str:
    """Return an agent's journal on the host that wrote it, by its folders."""
    return "/".join(["/elsewhere", *folders, "session.jsonl"])


def _restore(tree: _Tree, *, offered: tuple[str, ...] = ()) -> JournalChoice:
    """Restore ``_SESSION_ID`` from ``tree`` on a host that holds none of it."""
    return session_journal(
        _SESSION_ID,
        tree.read_session_parts(_SESSION_ID),
        client=tree,
        lossy=False,
        offered=frozenset(offered),
    )


class TestARestoreBringsBackTheSessionsAgents:
    """Each agent still running comes back from its own stored session, or is named."""

    @pytest.mark.parametrize("kind", ["persistent_agent", "watcher"])
    def test_a_running_agent_comes_back_from_its_session_in_the_new_journals_folder(
        self,
        kind: str,
    ) -> None:
        """Found by its journal's folder, whichever session below it holds that part."""
        folder = str(uuid4())
        stood = _running(kind, "helper", _elsewhere(uuid4().hex, folder))
        agent, fork = uuid4(), uuid4()
        said: list[SessionRecord] = [
            UserMessage(content="ping"),
            AssistantMessage(content="pong"),
        ]
        tree = _Tree(
            sessions={
                # Stood again at a window's start: one agent all the same.
                _SESSION_ID: _Stored(
                    parts={
                        0: (f"{uuid4().hex}.jsonl", "sagent", [stood, *_SAID, stood]),
                    },
                ),
                fork: _Stored(parts={0: (f"{uuid4().hex}.jsonl", "sagent", [])}),
                agent: _Stored(parts={0: (f"{folder}.jsonl", "sagent", said)}),
            },
            below={_SESSION_ID: [fork, agent]},
        )

        choice = _restore(tree)

        [(path, restored)] = choice.agents.items()
        assert path.parent.parent == choice.path.parent
        assert restored == RestoredAgent(
            session=agent,
            cli_session_id=_cli(agent),
            start=2,
        )
        assert _journal_lines(path) == said
        named = _running(kind, "helper", str(path))
        assert _journal_lines(choice.path) == [named, *_SAID, named]
        assert (choice.lost, choice.switched, tree.rows) == ((), (), [_SESSION_ID])

    def test_an_agent_s_own_running_agent_comes_back_in_its_folder(self) -> None:
        root, kid, grandkid = uuid4().hex, str(uuid4()), str(uuid4())
        kid_id, grandkid_id = uuid4(), uuid4()
        tree = _Tree(
            sessions={
                _SESSION_ID: _Stored(
                    parts={
                        0: (
                            f"{root}.jsonl",
                            "sagent",
                            [
                                _running(
                                    "persistent_agent",
                                    "kid",
                                    _elsewhere(root, kid),
                                ),
                            ],
                        ),
                    },
                ),
                kid_id: _Stored(
                    parts={
                        0: (
                            f"{kid}.jsonl",
                            "sagent",
                            [
                                _SAID[0],
                                _running(
                                    "persistent_agent",
                                    "grandkid",
                                    _elsewhere(root, kid, grandkid),
                                ),
                            ],
                        ),
                    },
                ),
                grandkid_id: _Stored(
                    parts={0: (f"{grandkid}.jsonl", "sagent", [_SAID[1]])},
                ),
            },
            below={_SESSION_ID: [kid_id], kid_id: [grandkid_id]},
        )

        choice = _restore(tree)

        at = {restored.session: path for path, restored in choice.agents.items()}
        assert at[kid_id].parent.parent == choice.path.parent
        assert at[grandkid_id].parent.parent == at[kid_id].parent
        assert _journal_lines(choice.path) == [
            _running("persistent_agent", "kid", str(at[kid_id])),
        ]
        assert _journal_lines(at[kid_id]) == [
            _SAID[0],
            _running("persistent_agent", "grandkid", str(at[grandkid_id])),
        ]
        assert _journal_lines(at[grandkid_id]) == [_SAID[1]]
        assert tree.rows == [_SESSION_ID, kid_id]

    def test_an_agent_that_saved_nothing_since_a_restore_comes_back_from_the_next(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """No stored part is named for its restored folder, so its id names it."""
        folder, agent, other = str(uuid4()), uuid4(), uuid4()
        stood = _running("watcher", "w", _elsewhere(uuid4().hex, folder))
        root = _Stored(parts={0: (f"{uuid4().hex}.jsonl", "sagent", [*_SAID, stood])})
        tree = _Tree(
            sessions={
                _SESSION_ID: root,
                other: _Stored(parts={0: (f"{uuid4()}.jsonl", "sagent", [])}),
                agent: _Stored(parts={0: (f"{folder}.jsonl", "sagent", [_SAID[1]])}),
            },
            below={_SESSION_ID: [other, agent]},
        )
        first = _restore(tree)
        [moved] = first.agents
        # The process stands its agent again where it now runs; the agent says nothing.
        root.parts[1] = (first.part, "sagent", [_running("watcher", "w", str(moved))])
        monkeypatch.setattr(resume, "state_dir", lambda: tmp_path / "next-host")

        second = _restore(tree)

        assert second.lost == ()
        [(path, restored)] = second.agents.items()
        assert path.parent.parent == second.path.parent
        assert path.parent.name != moved.parent.name
        assert (restored.session, _journal_lines(path)) == (agent, [_SAID[1]])

    @pytest.mark.parametrize(
        "case",
        ["no-session", "no-label", "no-conversation", "no-id"],
    )
    def test_an_agent_that_cannot_come_back_is_named_and_the_next_comes_back(
        self,
        case: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        root, folder, agent = uuid4().hex, str(uuid4()), uuid4()
        kept, watcher = str(uuid4()), uuid4()
        stood = _running("persistent_agent", "helper", _elsewhere(root, folder))
        if case == "no-label":
            stood = UncategorizedRecord(
                kind=stood.kind,
                payload=immutable(
                    {k: v for k, v in stood.payload.items() if k != "label"},
                ),
            )
        sessions = {
            # The one that cannot come back first: the one after it is still restored.
            _SESSION_ID: _Stored(
                parts={
                    0: (
                        f"{root}.jsonl",
                        "sagent",
                        [
                            *_SAID,
                            stood,
                            _running("watcher", "w", _elsewhere(root, kept)),
                        ],
                    ),
                },
            ),
            watcher: _Stored(parts={0: (f"{kept}.jsonl", "sagent", [_SAID[1]])}),
        }
        below: dict[UUID, list[UUID]] = {_SESSION_ID: [watcher]}
        if case == "no-conversation":
            notes: list[SessionRecord] = [SystemMessage(content="/effort high")]
            sessions[agent] = _Stored(parts={0: (f"{folder}.jsonl", "", notes)})
            below[_SESSION_ID].append(agent)
        elif case == "no-id":
            # Its records restore, but no start could re-open its session to go on in.
            sessions[agent] = _Stored(parts={0: (f"{folder}.jsonl", "sagent", [])})
            below[_SESSION_ID].append(agent)
        tree = _Tree(
            sessions=sessions,
            below=below,
            unnamed=frozenset({agent}) if case == "no-id" else frozenset(),
        )

        with caplog.at_level(logging.WARNING, logger=resume.__name__):
            choice = _restore(tree)

        [(path, restored)] = choice.agents.items()
        assert restored.session == watcher
        assert _journal_lines(choice.path) == [
            *_SAID,
            _running("watcher", "w", str(path)),
        ]
        named = "an agent" if case == "no-label" else "helper"
        assert choice.lost == (named,)
        assert _warned(caplog) == [
            (named, NotResumableError) if case == "no-conversation" else (named,),
        ]

    def test_with_no_list_of_its_agents_each_running_one_is_named(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        stood = [
            _running(kind, label, _elsewhere(uuid4().hex, str(uuid4())))
            for kind, label in (("persistent_agent", "helper"), ("watcher", "w"))
        ]
        tree = _Tree(
            sessions={
                _SESSION_ID: _Stored(
                    parts={0: (f"{uuid4().hex}.jsonl", "sagent", [*_SAID, *stood])},
                ),
            },
            refused=True,
        )

        with caplog.at_level(logging.WARNING, logger=resume.__name__):
            choice = _restore(tree)

        assert (_journal_lines(choice.path), choice.agents, choice.lost) == (
            list(_SAID),
            {},
            ("helper", "w"),
        )
        assert _warned(caplog) == [(_SESSION_ID, ClientError)]

    def test_a_running_agent_with_nothing_spawned_below_is_named(self) -> None:
        stood = _running("persistent_agent", "helper", _elsewhere(uuid4().hex, "kid"))
        tree = _Tree(
            sessions={
                _SESSION_ID: _Stored(
                    parts={0: (f"{uuid4().hex}.jsonl", "sagent", [*_SAID, stood])},
                ),
            },
        )

        choice = _restore(tree)

        assert (choice.agents, choice.lost, tree.rows) == (
            {},
            ("helper",),
            [_SESSION_ID],
        )

    def test_a_stopped_agent_stays_stopped_and_no_row_is_read(self) -> None:
        stood = _running("persistent_agent", "helper", _elsewhere(uuid4().hex, "kid"))
        withdrawn = UncategorizedRecord(
            kind="withdrawn",
            payload=immutable({"standing": "agent:helper"}),
        )
        tree = _Tree(
            sessions={
                _SESSION_ID: _Stored(
                    parts={
                        0: (
                            f"{uuid4().hex}.jsonl",
                            "sagent",
                            [stood, *_SAID, withdrawn],
                        ),
                    },
                ),
            },
        )

        choice = _restore(tree)

        assert (_journal_lines(choice.path), choice.agents, choice.lost) == (
            [*_SAID, withdrawn],
            {},
            (),
        )
        assert tree.rows == []

    def test_an_agent_s_model_the_host_lacks_is_stood_on_one_it_offers(self) -> None:
        folder, agent = str(uuid4()), uuid4()
        tree = _Tree(
            sessions={
                _SESSION_ID: _Stored(
                    parts={
                        0: (
                            f"{uuid4().hex}.jsonl",
                            "sagent",
                            [
                                _model(_SOL),
                                _running(
                                    "persistent_agent",
                                    "helper",
                                    _elsewhere(uuid4().hex, folder),
                                ),
                            ],
                        ),
                    },
                ),
                agent: _Stored(
                    parts={0: (f"{folder}.jsonl", "sagent", [_model(_PLAN)])},
                ),
            },
            below={_SESSION_ID: [agent]},
        )

        choice = _restore(tree, offered=("openai",))

        [path] = choice.agents
        assert [_stood(r) for r in _journal_lines(path)] == [
            {"model": "openai/sol-6.2", "cache": [], "standing": "model"},
        ]
        # The root's own model stood where it was; the helper's switch is told by name.
        assert (choice.unoffered, choice.switched) == ("", ("helper",))


_PLAN: Final = "work@anthropic-sub/opus-5.5+fullcontext+highthink"
"""A model line of a subscription, which a host that holds keys alone does not offer."""

_SOL: Final = "openai/sol-6.2+fullcontext+highthink"

_KEYED: Final = "work@anthropic/opus-5.5+fullcontext+highthink"
"""``_PLAN`` on the keyed provider its subscription's extends."""


class TestAHostThatLacksTheSessionsSignIn:
    """A restore on a host that offers only some providers, as a remote agent's."""

    def test_any_host_by_default_restores_the_model_as_it_stood(self) -> None:
        choice, stood = _restored_on(_PLAN, cache=(_SOL,))

        assert stood == {"model": _PLAN, "cache": [_SOL], "standing": "model"}
        assert choice.unoffered == ""

    def test_a_model_the_host_lacks_falls_back_on_sol_unless_another_is_named(
        self,
    ) -> None:
        choice, stood = _restored_on(_PLAN, offered=("anthropic", "openai"))

        assert stood == {"model": "openai/sol-6.2", "cache": [], "standing": "model"}
        assert choice.unoffered == "anthropic-sub"

    def test_a_cached_model_the_host_lacks_is_forgotten_at_no_charge(self) -> None:
        """Its settings serve no switch here; left in, sagent refuses the whole resume."""
        choice, stood = _restored_on(
            _SOL,
            cache=(_PLAN, "anthropic/haiku-4.5"),
            offered=("anthropic", "openai"),
        )

        assert stood == {
            "model": _SOL,
            "cache": ["anthropic/haiku-4.5"],
            "standing": "model",
        }
        assert choice.unoffered == ""

    def test_a_model_the_host_lacks_stays_on_the_key_its_provider_extends(self) -> None:
        """``AnthropicSub`` is an ``Anthropic``: the same model, settings and account."""
        choice, stood = _restored_on(
            _PLAN,
            cache=(_SOL,),
            offered=("anthropic", "openai"),
            keyed=(("anthropic-sub", "anthropic"),),
            fallback="openai/sol-6.2",
        )

        assert stood == {"model": _KEYED, "cache": [_SOL], "standing": "model"}
        assert choice.unoffered == "anthropic-sub"

    @pytest.mark.parametrize(
        ("cache", "model", "kept"),
        [
            ((_SOL,), _SOL, []),
            (("openai/sol-6.2 budget=auto",), "openai/sol-6.2 budget=auto", []),
            ((), "openai/sol-6.2", []),
            (
                ("openai/astra-6.2+highthink",),
                "openai/sol-6.2",
                ["openai/astra-6.2+highthink"],
            ),
        ],
        ids=["as its cache left it", "with its choices", "as named", "another kept"],
    )
    def test_with_no_key_of_the_vendor_s_it_falls_back_on_the_model_named(
        self,
        cache: tuple[str, ...],
        model: str,
        kept: list[str],
    ) -> None:
        choice, stood = _restored_on(
            _PLAN,
            cache=cache,
            offered=("openai",),
            fallback="openai/sol-6.2",
        )

        assert stood == {"model": model, "cache": kept, "standing": "model"}
        assert choice.unoffered == "anthropic-sub"

    @pytest.mark.parametrize(
        ("line", "cache", "restored"),
        [(_SOL, (), False), (_PLAN, (), True), (_SOL, (_PLAN,), True)],
        ids=["offered", "model-lacked", "cache-lacked"],
    )
    def test_a_held_journal_standing_on_a_provider_the_host_lacks_is_restored(
        self,
        line: str,
        cache: tuple[str, ...],
        restored: bool,
    ) -> None:
        """Continued as held, sagent would refuse its subscription's model outright."""
        folder = uuid4().hex
        records: list[SessionRecord] = [_SAID[0], _model(line, cache=cache)]
        held = _journal_here(folder, *records)
        stored = _Stored(parts={0: (f"{folder}.jsonl", "sagent", records)})

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
            offered=frozenset({"anthropic", "openai"}),
            keyed=(("anthropic-sub", "anthropic"),),
        )

        assert (choice.restored, choice.path == held) == (restored, not restored)
        assert _stood(_journal_lines(choice.path)[-1]) == {
            "model": _SOL if line == _SOL else _KEYED,
            "cache": [] if restored else list(cache),
            "standing": "model",
        }

    def test_a_held_journal_that_stood_no_model_is_continued(self) -> None:
        folder = uuid4().hex
        held = _journal_here(folder, *_SAID)
        stored = _Stored(parts={0: (f"{folder}.jsonl", "sagent", list(_SAID))})

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
            offered=frozenset({"openai"}),
        )

        assert (choice.path, choice.restored) == (held, False)

    def test_a_session_that_stood_no_model_restores_as_it_stood(self) -> None:
        stored = _Stored(parts={0: (f"{uuid4().hex}.jsonl", "sagent", list(_SAID))})

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
            offered=frozenset({"openai"}),
        )

        assert (_journal_lines(choice.path), choice.unoffered) == (list(_SAID), "")

    def test_only_the_model_standing_last_is_asked_about(self) -> None:
        """Sagent resumes on the last; an earlier one it no longer uses is no refusal."""
        stored = _Stored(
            parts={
                0: (f"{uuid4().hex}.jsonl", "sagent", [_model(_PLAN), _model(_SOL)]),
            },
        )

        choice = session_journal(
            _SESSION_ID,
            stored.listed(),
            client=stored,
            lossy=False,
            offered=frozenset({"openai"}),
        )

        assert [_stood(r) for r in _journal_lines(choice.path)] == [
            {"model": _PLAN, "cache": [], "standing": "model"},
            {"model": _SOL, "cache": [], "standing": "model"},
        ]


def _model(line: str, *, cache: tuple[str, ...] = ()) -> UncategorizedRecord:
    """Return the record sagent stands its model on."""
    return UncategorizedRecord(
        kind="model",
        payload=immutable({"model": line, "cache": list(cache), "standing": "model"}),
    )


def _stood(record: SessionRecord) -> dict[str, PlainTree]:
    """Return a ``model`` record's payload, its cache a list as it was written."""
    assert isinstance(record, UncategorizedRecord)
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in record.payload.items()
    }


def _restored_on(
    line: str,
    *,
    cache: tuple[str, ...] = (),
    offered: tuple[str, ...] = (),
    keyed: tuple[tuple[str, str], ...] = (),
    fallback: str = "",
) -> tuple[JournalChoice, dict[str, PlainTree]]:
    """Restore a session standing on ``line`` where ``offered`` are; return its model."""
    stored = _Stored(
        parts={
            0: (
                f"{uuid4().hex}.jsonl",
                "sagent",
                [_SAID[0], _model(line, cache=cache)],
            ),
        },
    )
    # Named only when given, so a refusal is the default's.
    choice = session_journal(
        _SESSION_ID,
        stored.listed(),
        client=stored,
        lossy=False,
        offered=frozenset(offered),
        keyed=keyed,
        **({"fallback": fallback} if fallback else {}),
    )
    said, stood = _journal_lines(choice.path)
    assert said == _SAID[0]
    assert choice.start == 2
    return choice, _stood(stood)


def _text(record: SessionRecord) -> str:
    assert isinstance(record, UserMessage | AssistantMessage)
    return record.content or ""


def _asked(request: str) -> Mapping[str, PlainTree]:
    """Return the ``extra`` Claude's blocks of one reply share."""
    return immutable({"requestId": f"req_{request}"})


def _call(call_id: str, request: str) -> ToolCall:
    return ToolCall(
        call_id=call_id,
        name="Read",
        arguments=immutable({"file_path": call_id}),
        extra=_asked(request),
    )


def _result(call_id: str) -> ToolMessage:
    return ToolMessage(
        call_id=call_id,
        state="done",
        result=BashResult(command=("ls",)),
    )


def _whole(message: str) -> str:
    """Return the pattern ``pytest.raises`` matches ``message`` by, and nothing more."""
    return f"^{re.escape(message)}$"


def _one_seal_short(
    client: PartReader,
    session_id: UUID,
    part: int,
    *,
    plaintext_only: bool,
) -> tuple[list[SessionRecord], list[str | None]]:
    """Read a part as ``read_part`` does, with its last seal missing."""
    records, sealed = read_part(client, session_id, part, plaintext_only=plaintext_only)
    return records, sealed[:-1]


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
