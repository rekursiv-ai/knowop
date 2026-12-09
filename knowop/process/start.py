"""Shared process arguments and start/attach handshake for CLI and agent tools."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Final, Protocol

import queue
import threading
import time

from trackinizer.client.errors import ClientError
from trackinizer.wire.wire_session_relay import (
    UP_WITHIN_SEC,
    Opened,
    ProcessLine,
    StateLine,
    start_failure,
)


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from contextlib import AbstractContextManager
    from datetime import timedelta
    from uuid import UUID

    from trackinizer.wire.wire_session_relay import (
        AgentProcess,
        ProcessSpec,
        ViewerFrame,
    )


_ATTACHED_SEC: Final = 120.0

_APPEND: Final = "--append-system-prompt"


class ProcessClient(Protocol):
    """The client calls needed to start and follow an agent process."""

    def start_process(self, session_id: UUID, spec: ProcessSpec) -> AgentProcess:
        """Start a process."""
        ...

    def lines_stream(
        self,
        session_id: UUID,
    ) -> AbstractContextManager[Iterator[ViewerFrame]]:
        """Open live frames, closing their HTTP stream on exit."""
        ...

    def read_process(self, session_id: UUID) -> AgentProcess | None:
        """Return the session's process, with its output for a writer of the session."""
        ...


def started_process(
    client: ProcessClient,
    *,
    session_id: UUID,
    spec: ProcessSpec,
) -> AgentProcess:
    """Start once the stream opens; return once this process's agent is up.

    Its agent is up once the process attached and then said what its agent does, as
    the server counts it: a client older than build-before-``Hello`` attaches first,
    then may fail to build its agent.

    Args:
      client: The session's client.
      session_id: The session to serve.
      spec: Where and how to run it.

    Returns:
      process: The attached process; one already serving the session as the server
        answered the start.

    Raises:
      ClientError: The server refused the start or the process detached, saying its
        agent's last ``Error:`` line while the server still holds its output.
      TimeoutError: The agent was not up by the deadline.

    """
    frames: queue.Queue[ViewerFrame | ClientError] = queue.Queue()
    stopped = threading.Event()
    with ExitStack() as cleanup, client.lines_stream(session_id) as lines:
        reader = threading.Thread(
            target=_read_lines,
            args=(lines, frames, stopped),
            name="lines",
            daemon=True,
        )
        reader.start()
        cleanup.callback(reader.join)
        try:
            deadline = time.monotonic() + _ATTACHED_SEC
            opened = _next_frame(frames, deadline=deadline, within=_ATTACHED_SEC)
            started = client.start_process(session_id, spec)
            process = _came_up(
                frames,
                started=started,
                opened=opened,
                deadline=deadline,
            )
            if process.state == "detached":
                why = _why(client, session_id=session_id, failed=process)
                raise ClientError(f"the process did not start: {why}")
            return process
        finally:
            stopped.set()


def start_args(limit: timedelta | None, args: Sequence[str]) -> tuple[str, ...]:
    """Return the process's time limit followed by sagent's arguments."""
    timed = () if limit is None else ("--time", slurm_time(limit))
    return (*timed, *args)


def appended(args: Sequence[str], text: str) -> tuple[str, ...]:
    """Return sagent's ``args`` with ``text`` appended to the agent's system prompt.

    Args:
      args: A start's sagent flags, each ``--append-system-prompt`` with its value,
        after it or after ``=``.
      text: What to append.

    Returns:
      flags: ``args``, with ``text`` ahead of the prompt ``args`` append, in the last
        ``--append-system-prompt``, which sagent keeps; ahead of ``args`` when they
        append none.

    """
    named = [
        at
        for at, word in enumerate(args)
        if word == _APPEND or word.startswith(f"{_APPEND}=")
    ]
    if not named:
        return (_APPEND, text, *args)
    at = named[-1]
    if args[at] == _APPEND:
        return (*args[: at + 1], f"{text}\n\n{args[at + 1]}", *args[at + 2 :])
    own = args[at].removeprefix(f"{_APPEND}=")
    return (*args[:at], f"{_APPEND}={text}\n\n{own}", *args[at + 1 :])


def slurm_time(limit: timedelta) -> str:
    """Write ``limit`` as Slurm's ``D-HH:MM:SS``."""
    minutes, seconds = divmod(limit.seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{limit.days}-{hours:02}:{minutes:02}:{seconds:02}"


def _read_lines(
    lines: Iterator[ViewerFrame],
    frames: queue.Queue[ViewerFrame | ClientError],
    stopped: threading.Event,
) -> None:
    try:
        for frame in lines:
            if stopped.is_set():
                break
            frames.put(frame)
    except ClientError as error:
        frames.put(error)


def _next_frame(
    frames: queue.Queue[ViewerFrame | ClientError],
    *,
    deadline: float,
    within: float,
) -> ViewerFrame:
    try:
        frame = frames.get(timeout=max(0.0, deadline - time.monotonic()))
    except queue.Empty:
        raise TimeoutError(f"the agent did not come up within {within:g} s") from None
    if isinstance(frame, ClientError):
        raise frame
    return frame


# Up only by its own word: the stream opened on it up, or it said what its agent does
# once it attached, frames coming in the session's order. An answer that it serves
# already says neither: it may be still to come up, or have attached after the stream
# opened. Once attached it has as long as the server gives it to come up.
def _came_up(
    frames: queue.Queue[ViewerFrame | ClientError],
    *,
    started: AgentProcess,
    opened: ViewerFrame,
    deadline: float,
) -> AgentProcess:
    """Follow ``started`` until its agent is up or it ends; return it as it last stood."""
    process, attached, up, within = started, False, False, _ATTACHED_SEC
    if (
        isinstance(opened, Opened)
        and opened.process is not None
        and opened.process.process_id == started.process_id
    ):
        attached = opened.process.state == "attached"
        up = attached and opened.state is not None
    while process.state != "detached" and not up:
        if attached and within != UP_WITHIN_SEC:
            within = UP_WITHIN_SEC
            deadline = time.monotonic() + within
        frame = _next_frame(frames, deadline=deadline, within=within)
        if (
            isinstance(frame, ProcessLine)
            and frame.process.process_id == started.process_id
        ):
            process = frame.process
            attached = process.state == "attached"
        elif isinstance(frame, StateLine):
            up = attached
    return process


# Its way back may have started already, the server's process then another one: its
# output is read only while the server still names the failed process.
def _why(client: ProcessClient, *, session_id: UUID, failed: AgentProcess) -> str:
    """Return why ``failed`` did not start, from its output when the server holds it."""
    try:
        read = client.read_process(session_id)
    except ClientError:
        return failed.reason
    if read is None or read.process_id != failed.process_id:
        return failed.reason
    return start_failure(failed, read.output)
