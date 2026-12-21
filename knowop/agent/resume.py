"""Pick the journal an agent process continues a stored session in, on this host.

A session is the parts the server stores, each one journal's records, named for the
journal's folder: ``<folder>.jsonl``. A process continues the newest part's own
journal when this host holds it whole; otherwise it restores every stored part into a
new journal (:func:`~knowop.agent.materialize.materialize`), so nothing
local is renamed, merged or deleted.

A restore stands its model on what this host offers. A remote agent signs in with
keys alone, so a session that ran on a subscription (``anthropic-sub``) would not
resume there: sagent resumes on the model its journal stood, or not at all. The
restore forgets each cached model the host lacks, and moves a model it lacks to the
same model on the keyed provider its provider extends, else to a fallback.

A restore brings the session's agents back too. Its journal stands a record for each
agent still running (a persistent child, a watcher), naming that agent's own journal
on the host that wrote it. Each such agent's session is the one spawned below this one
whose part is named for that journal's folder, as the publisher names it (a fork's
copies keep their parts' names and ``cli_session_id``); it is restored the same way, in
a folder of the new journal's, as sagent places a child's (``child_journal``), and the
record names it there. That folder is named from the session's ``cli_session_id``, by
which the next restore finds an agent that has stored no part under it since. The
publisher goes on in that session, re-opened by its ``cli_session_id`` below its
spawner's. An agent whose session is not found, names no
``cli_session_id`` or does not restore is left out, as before, and named in
:attr:`JournalChoice.lost`. One whose model moved, as the session's own may, is named
in :attr:`JournalChoice.switched`.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, NotRequired, Protocol, TypedDict
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import logging
import re

from trackinizer.client.conversation import PartReader, read_part
from trackinizer.client.errors import ClientError
from trackinizer.lib.userdirs import state_dir
from trackinizer.sagent.journal.jsonl import read_record
from trackinizer.sagent.journal.types import (
    SessionRecord,
    UncategorizedRecord,
    apply_standing,
)
from treekle import ReadError, from_plain, immutable

from knowop.agent.errors import (
    CiphertextDroppedError,
    LossyConversionError,
    NotResumableError,
)
from knowop.agent.materialize import materialize
from knowop.agent.truncate import was_truncated, without_note


if TYPE_CHECKING:
    from collections.abc import Sequence

    from trackinizer.wire.wire_session_ir import PartBody
    from treekle import PlainTree


__all__ = ["AgentReader", "JournalChoice", "RestoredAgent", "session_journal"]


_STANDING_CHILDREN: Final = frozenset({"persistent_agent", "watcher"})
"""The standing records that make sagent start a child again from its journal, which
a restored session's host does not hold."""

_READS: Final = 4
"""How many reads of the server run at once: under the 8 connections a ``Client``
pools, past which a read waits 5 s for one and fails."""

logger = logging.getLogger(__name__)


class AgentReader(PartReader, Protocol):
    """What a restore needs of a client: a session's parts and records, and its row."""

    def get(self, path: str, *, timeout: float | None = None) -> PlainTree:
        """Read ``path``: a session's row and links, ``/api/web/get/<id>``."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class RestoredAgent:
    """An agent's journal a restore wrote, and the session it continues."""

    session: UUID
    """The agent's own session, which its journal's records go on in."""

    cli_session_id: str
    """The session's ``cli_session_id``: a start ``spawned_by`` its spawner's session
    under it re-opens the session, as an agent process's key may."""

    start: int
    """The journal's first record not yet stored: the stored ones are its records."""


@dataclass(frozen=True, slots=True, kw_only=True)
class JournalChoice:
    """The journal an agent process writes, and the part its records are stored in."""

    path: Path
    """The journal, ``<session's folder>/<folder>/session.jsonl``; it may not exist."""

    part: str
    """The part's name, ``<folder>.jsonl``."""

    start: int
    """The position of the journal's first record not yet stored."""

    restored: bool
    """Whether the journal was written afresh from the session's stored parts."""

    unoffered: str = ""
    """The provider the session's model stood on, which this host lacks, so another
    stands in for it; empty when none does."""

    agents: Mapping[Path, RestoredAgent] = field(
        default_factory=dict[Path, RestoredAgent],
    )
    """Each agent's journal the restore wrote, at any depth, and what it continues."""

    lost: tuple[str, ...] = ()
    """The label of each running agent the restore could not bring back."""

    switched: tuple[str, ...] = ()
    """The label of each agent brought back whose model moved, as ``unoffered`` says
    the session's own did."""


def session_journal(
    session_id: UUID,
    parts: Sequence[PartBody],
    *,
    client: AgentReader,
    lossy: bool,
    offered: Collection[str] = (),
    keyed: Collection[tuple[str, str]] = (),
    fallback: str = "openai/sol-6.2",
) -> JournalChoice:
    """Return the journal an agent process continues ``session_id`` in, on this host.

    The newest part's own journal, when this host holds it whole and its model stands
    on what ``offered`` holds; for a session with
    no parts, the newest journal this host wrote for it, else a new one; and
    otherwise one written from every stored part, in a new folder, so nothing local
    is renamed, merged or deleted.

    Args:
      session_id: The session.
      parts: Its parts, as the server lists them.
      client: Reads a part's records, to restore one, and the sessions spawned below
        it, to restore its agents.
      lossy: Whether to restore a part holding a record capture cut.
      offered: The providers this host's agent may use, by their own names; empty
        for every provider, whose models a restore stands as they stood.
      keyed: Each provider ``offered`` lacks, paired with the offered keyed one it
        extends, which serves its models under the same names (``anthropic-sub``,
        ``anthropic``).
      fallback: ``PROVIDER/MODEL``, what a restore stands a model ``offered`` lacks
        on when ``keyed`` pairs its provider with none.

    Returns:
      choice: The journal, its part, and where that part's upload starts.

    Raises:
      NotResumableError: No part has a native format.
      LossyConversionError: A part holds a cut record and ``lossy`` is false.

    """
    folder = state_dir() / "rekursiv-ai" / "knowop" / "journals" / str(session_id)
    if not parts:
        # No upload of its landed: the journal a process here wrote goes on, all of it
        # to be uploaded, or the records only it holds would be left behind.
        unstored = max(
            folder.glob("*/session.jsonl"),
            key=lambda path: path.stat().st_mtime,
            default=folder / uuid4().hex / "session.jsonl",
        )
        return JournalChoice(
            path=unstored,
            part=f"{unstored.parent.name}.jsonl",
            start=0,
            restored=False,
        )
    last = max(parts, key=lambda each: each.part)
    kept = _held_journal(folder, last)
    if kept is not None and _stands_offered(kept, offered=offered):
        return JournalChoice(
            path=kept,
            part=last.name,
            start=last.records,
            restored=False,
        )
    return _restored(
        session_id,
        parts,
        client=client,
        lossy=lossy,
        folder=folder,
        offered=offered,
        keyed=keyed,
        fallback=fallback,
    )


# The part names its journal's folder, which this host may hold; a name that is not a
# folder's, such as one holding a ``..``, names none.
def _held_journal(folder: Path, part: PartBody) -> Path | None:
    """Return this host's journal of ``part``, if it holds every record stored."""
    if re.fullmatch(r"[0-9a-f]{32}\.jsonl", part.name) is None:
        return None
    path = folder / part.name.removesuffix(".jsonl") / "session.jsonl"
    return path if path.is_file() and _lines(path) >= part.records else None


# A held journal goes on as written: sagent would refuse one whose model stands on a
# provider this host lacks, as a subscription's journal on a keys-only start. Restored
# instead, it stands on one offered, as a journal this host does not hold would.
def _stands_offered(path: Path, *, offered: Collection[str]) -> bool:
    """Return whether the model ``path`` stands last, and its cache, are all ``offered``."""
    if not offered:
        return True
    with path.open("rb") as journal:
        stood = [
            record
            for line in journal
            if isinstance(record := read_record(line), UncategorizedRecord)
            and record.kind == "model"
        ]
    if not stood:
        return True
    was = from_plain(stood[-1].payload, _Stood)
    return all(_provider(line) in offered for line in [was["model"], *was["cache"]])


@dataclass(frozen=True, slots=True, kw_only=True)
class _Restore:
    """What every journal of one restore is written with, its agents' too."""

    client: AgentReader
    lossy: bool
    offered: Collection[str]
    keyed: Collection[tuple[str, str]]
    fallback: str
    agents: dict[Path, RestoredAgent]
    """Each agent's journal written so far."""

    lost: list[str]
    """Each running agent left out so far, by label."""

    switched: list[str]
    """Each agent restored so far whose model moved off a provider this host lacks."""


def _restored(
    session_id: UUID,
    parts: Sequence[PartBody],
    *,
    client: AgentReader,
    lossy: bool,
    folder: Path,
    offered: Collection[str],
    keyed: Collection[tuple[str, str]],
    fallback: str,
) -> JournalChoice:
    """Write a new journal holding every stored part's records, and its agents'."""
    restore = _Restore(
        client=client,
        lossy=lossy,
        offered=offered,
        keyed=keyed,
        fallback=fallback,
        agents={},
        lost=[],
        switched=[],
    )
    path, unoffered = _written(
        session_id,
        parts,
        folder=folder,
        name=uuid4().hex,
        restore=restore,
    )
    # Counted as stored, so the host's model goes up in no part: a later restore on a
    # host that holds the session's own sign-in resumes on the model it stood.
    return JournalChoice(
        path=path,
        part=f"{path.parent.name}.jsonl",
        start=_lines(path),
        restored=True,
        unoffered=unoffered,
        agents=restore.agents,
        lost=tuple(restore.lost),
        switched=tuple(restore.switched),
    )


# Each part replays as it was captured, in order, into one journal, in a folder named
# first so that its agents' journals are written in it before it: the journal goes on
# where the last left off, naming them there.
def _written(
    session_id: UUID,
    parts: Sequence[PartBody],
    *,
    folder: Path,
    name: str,
    restore: _Restore,
) -> tuple[Path, str]:
    """Write a session's journal and its running agents'; return it and whose model moved."""
    # Any CLI's part resumes: its records are sagent's. A formatless part holds a
    # capture's notes, never a conversation (``ManifestBody.format``).
    native = [part for part in parts if part.format]
    if not native:
        raise NotResumableError(
            f"session {session_id} holds no part with a native format, so there is "
            "no conversation to continue; it stays readable",
        )
    records: list[SessionRecord] = []
    sealed: list[str | None] = []
    for read, seals in _read_together(
        lambda part: _captured(restore.client, session_id, part, lossy=restore.lossy),
        sorted(native, key=lambda each: each.part),
    ):
        records.extend(read)
        sealed.extend(seals)
    moved = _agents_written(session_id, records, into=folder / name, restore=restore)
    kept = [
        (named, seal)
        for record, seal in zip(records, sealed, strict=True)
        if (named := _renamed(record, moved)) is not None
    ]
    records = [record for record, _ in kept]
    unoffered = (
        _offered_model(
            records,
            offered=restore.offered,
            keyed=restore.keyed,
            fallback=restore.fallback,
        )
        if restore.offered
        else ""
    )
    path = materialize(
        records,
        sealed=[seal for _, seal in kept],
        folder=folder,
        name=name,
    )
    return path, unoffered


# The agents still running are those sagent would start again: the records in force at
# the journal's end, as it reads them. One agent's records repeat at each window's
# start, all naming the same journal.
def _agents_written(
    session_id: UUID,
    records: Sequence[SessionRecord],
    *,
    into: Path,
    restore: _Restore,
) -> dict[str, Path]:
    """Restore each running agent's journal in ``into``; return each one's old and new."""
    standing: dict[str, UncategorizedRecord] = {}
    for record in records:
        apply_standing(standing, record)
    running = {
        journal: from_plain(record.payload.get("label"), str, default="an agent")
        for record in standing.values()
        if record.kind in _STANDING_CHILDREN
        and isinstance(journal := record.payload.get("journal"), str)
    }
    if not running:
        return {}
    try:
        spawned = _spawned(restore.client, session_id)
    except (ClientError, ReadError) as e:
        logger.warning(
            "could not list the agents of session %s: %s",  # pragma: no mutate[diagnostic-text] -- Only an operator reads this warning.
            session_id,
            e,
        )
        restore.lost.extend(running.values())
        return {}
    moved: dict[str, Path] = {}
    for journal, label in running.items():
        agent, cli_session_id = _spawned_agent(Path(journal), spawned)
        if agent is None or cli_session_id is None:
            logger.warning(
                "no stored session of agent %r to go on in",  # pragma: no mutate[diagnostic-text] -- Only an operator reads this warning.
                label,
            )
            restore.lost.append(label)
            continue
        try:
            path, unoffered = _written(
                agent,
                restore.client.read_session_parts(agent),
                folder=into,
                name=_restored_folder(cli_session_id, within=into.name),
                restore=restore,
            )
        except (
            ClientError,
            CiphertextDroppedError,
            LossyConversionError,
            NotResumableError,
            ReadError,
        ) as e:
            logger.warning(
                "not restoring agent %r: %s",  # pragma: no mutate[diagnostic-text] -- Only an operator reads this warning.
                label,
                e,
            )
            restore.lost.append(label)
            continue
        if unoffered:
            restore.switched.append(label)
        moved[journal] = path
        restore.agents[path] = RestoredAgent(
            session=agent,
            cli_session_id=cli_session_id,
            start=_lines(path),
        )
    return moved


def _renamed(record: SessionRecord, moved: Mapping[str, Path]) -> SessionRecord | None:
    """Return ``record`` naming its agent's restored journal; ``None`` for one not restored."""
    if not (
        isinstance(record, UncategorizedRecord) and record.kind in _STANDING_CHILDREN
    ):
        return record
    journal = moved.get(from_plain(record.payload.get("journal"), str, default=""))
    if journal is None:
        return None
    return UncategorizedRecord(
        kind=record.kind,
        payload=immutable({**record.payload, "journal": str(journal)}),
    )


class _Link(TypedDict):
    """What of a link to a row ``/api/web/get`` lists a restore reads."""

    id: str
    kind: str
    cli_session_id: NotRequired[str | None]
    """A session's; the server lists it for a session alone."""


_NONE: Final = (None, None)
"""What a restore knows of a session it did not find."""


class _Below(TypedDict, total=False):
    """The rows linked to a session, by the link's kind."""

    produced_by: list[_Link]


class _Row(TypedDict):
    """What of a session's row ``/api/web/get`` answers a restore reads."""

    backlinks: _Below


# A spawned session hangs below its spawner ``produced_by`` it; a fork's copy of an agent
# below the fork's. Its parts keep the names they were sent under.
def _spawned(
    client: AgentReader,
    session_id: UUID,
) -> dict[str, tuple[UUID, str | None]]:
    """Return each part name of the sessions spawned below ``session_id``: whose, and its id."""
    row = from_plain(client.get(f"/api/web/get/{session_id}"), _Row)
    below = [
        (UUID(link["id"]), link.get("cli_session_id"))
        for link in row["backlinks"].get("produced_by", [])
        if link["kind"] == "AgentSession"
    ]
    listed = _read_together(lambda each: client.read_session_parts(each[0]), below)
    found: dict[str, tuple[UUID, str | None]] = {}
    for each, parts in zip(below, listed, strict=True):
        for part in parts:
            found.setdefault(part.name, each)
    return found


# A restore moves an agent's journal to a folder no stored part is named for until the
# agent next saves, and an idle one may be moved again before it does.
def _spawned_agent(
    journal: Path,
    spawned: Mapping[str, tuple[UUID, str | None]],
) -> tuple[UUID, str | None] | tuple[None, None]:
    """Return whose ``journal`` is, by its stored part or as a restore named it."""
    folder = journal.parent
    stored = spawned.get(f"{folder.name}.jsonl")
    if stored is not None:
        return stored
    return next(
        (
            each
            for each in spawned.values()
            if each[1] is not None
            and _restored_folder(each[1], within=folder.parent.name) == folder.name
        ),
        _NONE,
    )


# The id, not the session's: a copy of the chat keeps it and holds sessions of its own.
def _restored_folder(cli_session_id: str, *, within: str) -> str:
    """Return the folder a restore into the folder ``within`` writes an agent in."""
    return uuid5(NAMESPACE_URL, f"{within}/{cli_session_id}").hex


def _read_together[S, T](read: Callable[[S], T], each: Iterable[S]) -> list[T]:
    """Return ``read`` of each of ``each``, in order, :data:`_READS` at a time."""
    with ThreadPoolExecutor(max_workers=_READS) as pool:
        return list(pool.map(read, each))


class _Stood(TypedDict):
    """What of sagent's standing ``model`` record a restore reads."""

    model: str
    cache: list[str]


# Sagent resumes on the model its newest ``model`` record stands, and builds each
# line's model from that line's provider alone, the cache's too: one line this host
# lacks fails the whole resume.
def _offered_model(
    records: list[SessionRecord],
    *,
    offered: Collection[str],
    keyed: Collection[tuple[str, str]],
    fallback: str,
) -> str:
    """Stand the newest model on what ``offered`` holds, in place; return whose it moved."""
    stood = [
        at
        for at, record in enumerate(records)
        if isinstance(record, UncategorizedRecord) and record.kind == "model"
    ]
    if not stood:
        return ""
    record = records[stood[-1]]
    assert isinstance(record, UncategorizedRecord)
    was = from_plain(record.payload, _Stood)
    cache = [line for line in was["cache"] if _provider(line) in offered]
    model = was["model"]
    if _provider(model) not in offered:
        kept = [line for line in cache if _bare(line) == _bare(fallback)]
        model = _keyed(model, keyed=keyed) or (kept or [fallback])[0]
        cache = [line for line in cache if line != model]
    records[stood[-1]] = UncategorizedRecord(
        kind=record.kind,
        payload=immutable({**record.payload, "model": model, "cache": cache}),
    )
    return "" if model == was["model"] else _provider(was["model"])


def _keyed(line: str, *, keyed: Collection[tuple[str, str]]) -> str:
    """Return ``line`` on the keyed provider ``keyed`` pairs its provider with, else ``""``."""
    signed, _, rest = line.partition("/")
    account, at, provider = signed.rpartition("@")
    on = dict(keyed).get(provider, "")
    return f"{account}{at}{on}/{rest}" if on else ""


def _provider(line: str) -> str:
    """Return the provider a model line names: ``work@openai/sol`` is ``openai``'s."""
    return line.partition("/")[0].rpartition("@")[2]


def _bare(line: str) -> str:
    """Return a model line without its tags or choices: ``openai/sol+highthink`` is ``openai/sol``."""
    return line.partition("+")[0].partition(" ")[0]


def _captured(
    client: PartReader,
    session_id: UUID,
    part: PartBody,
    *,
    lossy: bool,
) -> tuple[list[SessionRecord], list[str | None]]:
    """Read one part as it was captured: each record, and each one's seal."""
    # Read WITH the ciphertext, unlike a viewer: a replay is the one caller that needs the
    # sealed half, since the provider validates it.
    records, sealed = read_part(client, session_id, part.part, plaintext_only=False)
    if not lossy and (cut := sum(map(was_truncated, records))):
        raise LossyConversionError(
            f"{cut} record(s) of session {session_id} were truncated at capture "
            "to fit an upload",
        )
    # The note is Trackinizer's, not sagent's: the writer replays an uncategorized
    # record's payload verbatim, note and all.
    return [without_note(record) for record in records], sealed


def _lines(path: Path) -> int:
    """Return how many records a journal holds: its lines, blank ones aside."""
    with path.open("rb") as journal:
        return sum(1 for line in journal if line.strip())
