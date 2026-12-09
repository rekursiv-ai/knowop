"""The shared process start keeps the CLI's attach handshake and arguments."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Final, override
from uuid import UUID

import queue
import threading
import time

from trackinizer.client.errors import ClientError
from trackinizer.wire.wire_session_relay import (
    AgentProcess,
    Opened,
    ProcessLine,
    ProcessSpec,
    ViewerFrame,
)

import pytest

from knowop.process import start
from knowop.process.command import parse_run, run_parser
from knowop.process.main_test import _SESSION, _STATE, _attached, _Server


if TYPE_CHECKING:
    from collections.abc import Generator, Iterator


@pytest.mark.parametrize("timed", [[], ["--time", "1-2:03:04"]])
def test_arguments_keep_the_time_first_and_sagent_words_unchanged(
    timed: list[str],
) -> None:
    flags, args = parse_run(run_parser(), [*timed, "--", "--name", "lead"])
    expected = (
        ("--time", "1-02:03:04", "--name", "lead") if timed else ("--name", "lead")
    )
    assert start.start_args(flags.time_limit, args) == expected


@pytest.mark.parametrize(
    ("args", "flags"),
    [
        (("--model", "opus"), ("--append-system-prompt", "Told.", "--model", "opus")),
        (
            ("--name", "lead", "--append-system-prompt", "Lead it.", "--model", "o"),
            (
                "--name",
                "lead",
                "--append-system-prompt",
                "Told.\n\nLead it.",
                "--model",
                "o",
            ),
        ),
        (
            ("--append-system-prompt", "One.", "--append-system-prompt", "Two."),
            (
                "--append-system-prompt",
                "One.",
                "--append-system-prompt",
                "Told.\n\nTwo.",
            ),
        ),
        (
            ("--append-system-prompt", "One.", "--append-system-prompt=Two.", "--x"),
            (
                "--append-system-prompt",
                "One.",
                "--append-system-prompt=Told.\n\nTwo.",
                "--x",
            ),
        ),
    ],
    ids=[
        "names-the-flag-when-the-start-appends-none",
        "ahead-of-the-start-s-own",
        "in-the-last-it-names-which-sagent-keeps",
        "after-its-equals-sign",
    ],
)
def test_appended_text_joins_the_system_prompt_sagent_keeps(
    args: tuple[str, ...],
    flags: tuple[str, ...],
) -> None:
    """The last ``--append-system-prompt`` a start names is the one sagent keeps."""
    assert start.appended(args, "Told.") == flags


@pytest.mark.parametrize("state", ["attached", "starting"])
def test_attaches_only_the_requested_process(state: str) -> None:
    client = _Server(version=1)
    client.answer = _attached(state)
    client.frames = [
        Opened(),
        Opened(),
        ProcessLine(process=_attached("detached", process=UUID(int=99))),
        ProcessLine(process=_attached()),
        _STATE,
    ]
    assert (
        start.started_process(client, session_id=_SESSION, spec=ProcessSpec()).state
        == "attached"
    )
    assert client.started == [ProcessSpec()]
    assert client.reader == ("lines", True)


def test_a_started_process_is_up_once_its_agent_says_what_it_does() -> None:
    """A client older than build-before-``Hello`` attaches, then fails to build."""
    client = _Server(version=1)
    client.answer = _attached("starting")
    client.frames = [
        Opened(),
        ProcessLine(process=_attached()),
        ProcessLine(process=_attached("detached")),
    ]
    with pytest.raises(ClientError, match="the process did not start: it crashed"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())


def test_what_an_agent_said_before_the_start_attached_is_not_its_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent it replaces may say what it does after the start; that is not this one."""
    client = _Server(version=1)
    client.answer = _attached("starting")
    client.frames = [Opened(), _STATE, ProcessLine(process=_attached())]
    monkeypatch.setattr(start, "_ATTACHED_SEC", 0.001)
    monkeypatch.setattr(start, "UP_WITHIN_SEC", 0.001)
    with pytest.raises(TimeoutError, match=r"did not come up within 0\.001 s"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())


_ATTACH_THEN_SAY: Final = (ProcessLine(process=_attached()), _STATE)


@pytest.mark.parametrize(
    ("opened", "word"),
    [
        (Opened(process=_attached(), state=_STATE.state), ()),
        (Opened(process=_attached()), (_STATE,)),
        (Opened(process=_attached("starting")), _ATTACH_THEN_SAY),
        (
            Opened(process=_attached(process=UUID(int=99)), state=_STATE.state),
            _ATTACH_THEN_SAY,
        ),
        (Opened(), _ATTACH_THEN_SAY),
    ],
    ids=["up", "attached, still to come up", "starting", "another's", "none"],
)
def test_an_answer_already_serving_is_up_once_its_own_agent_is_known_to_be(
    monkeypatch: pytest.MonkeyPatch,
    opened: Opened,
    word: tuple[ViewerFrame, ...],
) -> None:
    """The server answers a start on its own host with the one already serving.

    It is up when the stream opened on it up, or once it attached and then said what
    its agent does; an agent's word before its process attached is another's.
    """
    client = _Server(version=1)
    client.answer = _attached()
    monkeypatch.setattr(start, "_ATTACHED_SEC", 0.001)
    monkeypatch.setattr(start, "UP_WITHIN_SEC", 0.001)
    if word:
        client.frames = [opened, *word[:-1]]
        with pytest.raises(TimeoutError, match="did not come up"):
            _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())
    client.frames = [opened, *word]
    assert start.started_process(client, session_id=_SESSION, spec=ProcessSpec())


@pytest.mark.parametrize(
    "opened",
    [Opened(process=_attached("starting")), Opened()],
    ids=["starting", "none"],
)
def test_an_answer_already_serving_is_not_up_by_a_word_said_before_it_attached(
    monkeypatch: pytest.MonkeyPatch,
    opened: Opened,
) -> None:
    client = _Server(version=1)
    client.answer = _attached()
    client.frames = [opened, _STATE]
    monkeypatch.setattr(start, "_ATTACHED_SEC", 0.001)
    monkeypatch.setattr(start, "UP_WITHIN_SEC", 0.001)
    with pytest.raises(TimeoutError, match="did not come up"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())


def test_once_its_process_attached_the_agent_has_the_server_s_time_to_come_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restoring a long session may outlast the wait for its ``Hello``."""
    client = _Server(version=1)
    client.answer = _attached("starting")
    client.frames = [Opened(), ProcessLine(process=_attached()), _STATE]
    monkeypatch.setattr(start, "_ATTACHED_SEC", 1.0)
    monkeypatch.setattr(start, "UP_WITHIN_SEC", 100.0)
    ahead: list[float] = []
    wait = start._next_frame

    def timed(
        frames: queue.Queue[ViewerFrame | ClientError],
        *,
        deadline: float,
        within: float,
    ) -> ViewerFrame:
        ahead.append(deadline - time.monotonic())
        return wait(frames, deadline=deadline, within=within)

    monkeypatch.setattr(start, "_next_frame", timed)

    assert start.started_process(client, session_id=_SESSION, spec=ProcessSpec())
    assert [left <= 1.0 for left in ahead] == [True, True, False]
    assert 99.0 < ahead[-1] <= 100.0


class _Read(_Server):
    """A server whose ``GET`` of the process answers ``read``, or refuses."""

    def __init__(self, read: AgentProcess | ClientError) -> None:
        super().__init__(version=1)
        self.read = read

    @override
    def read_process(self, session_id: UUID) -> AgentProcess | None:
        assert session_id == _SESSION
        if isinstance(self.read, ClientError):
            raise self.read
        return self.read


@pytest.mark.parametrize(
    ("read", "why"),
    [
        (
            _attached("detached").model_copy(update={"output": "Error: no 'x'\n"}),
            "Error: no 'x'",
        ),
        # Its way back started already: the server's process is no longer this one.
        (
            _attached(process=UUID(int=99)).model_copy(update={"output": "Error: no"}),
            "it crashed",
        ),
        (ClientError("GET process: 503"), "it crashed"),
    ],
    ids=["its own output", "another process's", "unread"],
)
def test_a_start_that_failed_says_its_agent_s_error_when_the_server_still_holds_it(
    read: AgentProcess | ClientError,
    why: str,
) -> None:
    client = _Read(read)
    client.answer = _attached("starting")
    client.frames = [
        Opened(),
        ProcessLine(process=_attached()),
        ProcessLine(process=_attached("detached")),
    ]
    with pytest.raises(ClientError, match=f"^the process did not start: {why}$"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())


@pytest.mark.parametrize("state", ["starting", "detached"])
def test_detachment_reports_its_reason(state: str) -> None:
    client = _Server(version=1)
    client.answer = _attached(state)
    client.frames = [Opened(), ProcessLine(process=_attached("detached"))]
    with pytest.raises(ClientError, match="the process did not start: it crashed"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())


def test_lines_refusal_opens_no_process() -> None:
    client = _Server(version=1)
    client.lines_refused = True
    with pytest.raises(ClientError, match="GET lines"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())
    assert client.started == []


def test_attachment_timeout_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Server(version=1)
    client.answer = _attached("starting")
    client.frames = [Opened()]
    monkeypatch.setattr(start, "_ATTACHED_SEC", 0.001)
    with pytest.raises(TimeoutError, match=r"did not come up within 0\.001 s"):
        _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())
    assert len(client.started) == 1


class _BlockingLines(_Server):
    def __init__(self) -> None:
        super().__init__(version=1)
        self.answer = _attached("starting")
        self.frames = [Opened(), ProcessLine(process=_attached()), _STATE]
        self.start_failure: ClientError | None = None
        self.stream_closed = threading.Event()
        self.worker: threading.Thread | None = None

    @override
    def open_lines(self, session_id: UUID) -> Iterator[ViewerFrame]:
        del session_id
        self.worker = threading.current_thread()
        yield from self.frames
        _ = self.stream_closed.wait(0.05)

    @override
    def start_process(self, session_id: UUID, spec: ProcessSpec) -> AgentProcess:
        if self.start_failure is not None:
            raise self.start_failure
        return super().start_process(session_id, spec)

    @override
    @contextmanager
    def lines_stream(self, session_id: UUID) -> Generator[Iterator[ViewerFrame]]:
        try:
            yield self.open_lines(session_id)
        finally:
            self.stream_closed.set()

    def close_reader(self) -> None:
        self.stream_closed.set()
        if self.worker is not None:
            self.worker.join()


def test_attachment_closes_the_stream_and_joins_the_reader() -> None:
    client = _BlockingLines()
    try:
        assert (
            start.started_process(client, session_id=_SESSION, spec=ProcessSpec()).state
            == "attached"
        )
        assert client.stream_closed.is_set()
        assert client.worker is not None
        assert not client.worker.is_alive()
    finally:
        client.close_reader()


@pytest.mark.parametrize("failure", ["detached", "start refused", "timeout"])
def test_every_start_error_closes_the_stream_and_joins_the_reader(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _BlockingLines()
    if failure == "detached":
        client.answer = _attached("detached")
    elif failure == "start refused":
        client.start_failure = ClientError("start refused")
    else:
        client.frames = [Opened()]
        monkeypatch.setattr(start, "_ATTACHED_SEC", 0.001)
    try:
        with pytest.raises((ClientError, TimeoutError), match=r"did not|start refused"):
            _ = start.started_process(client, session_id=_SESSION, spec=ProcessSpec())
        assert client.stream_closed.is_set()
        assert client.worker is not None
        assert not client.worker.is_alive()
    finally:
        client.close_reader()


def test_reader_discards_frames_after_its_owner_stops() -> None:
    frames: queue.Queue[ViewerFrame | ClientError] = queue.Queue()
    stopped = threading.Event()
    stopped.set()
    start._read_lines(iter([Opened()]), frames, stopped)
    assert frames.empty()


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
