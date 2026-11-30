"""Fakes the shell tests share: scripted servers and peers.

Each test module keeps its own tests; what more than one reads lives here, so no test
module imports another.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Self, override

import asyncio
import sys
import threading
import uuid

from trackinizer.client.errors import ClientError
from trackinizer.lib.posix.host import Frame, decode_frame, encode_frame
from trackinizer.lib.userdirs import state_dir
from trackinizer.wire import wire_terminals
from trackinizer.wire.wire_host_job import HostJobSpec
from trackinizer.wire.wire_terminals import TerminalWait
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.http11 import Response

from knowop.connect import terminal_serving
from knowop.connect.job_folder import JobFolder
from knowop.connect.terminal_serving import TerminalServing


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import pytest

    from knowop.connect.terminal_direct import PeerFactory


__all__ = [
    "_CREDENTIAL",
    "_HOST",
    "_INSTANCE",
    "_Client",
    "_FakeSocket",
    "_Messages",
    "_ScriptedPeer",
    "_SetOnceHeld",
    "_connect",
    "_connector",
    "_folder",
    "_opened",
    "_python",
    "_startup_log",
    "_status",
    "_terminal_run",
    "_terminal_serving",
    "_unscoped",
]


_HOST: Final = uuid.UUID(int=1)
_INSTANCE: Final = uuid.UUID(int=2)
# The host credential the terminal tests send and expect back, spelled once.
_CREDENTIAL: Final = "trax_machine_" + "0" * 32 + "_" + "c" * 43


class _Client:
    """Hands out scripted waits; once they run out it blocks like a held request."""

    def __init__(self, answers: Sequence[TerminalWait | ClientError]) -> None:
        self._answers = list(answers)
        self.idle = threading.Event()
        self.closed = threading.Event()
        self.failed = threading.Event()
        """Set once a scripted error has been raised."""

    def wait_terminals(
        self,
        host_id: uuid.UUID,
        *,
        instance: uuid.UUID,
        wait_sec: float,
    ) -> TerminalWait | None:
        if (host_id, instance, wait_sec) != (_HOST, _INSTANCE, 25):
            raise ValueError(
                "Expected (host_id, instance, wait_sec) == (_HOST, _INSTANCE, 25).",
            )
        if self._answers:
            answer = self._answers.pop(0)
            if isinstance(answer, ClientError):
                self.failed.set()
                raise answer
            return answer
        self.idle.wait(0.005)
        return None

    def close(self) -> None:
        self.closed.set()


def _opened(**fields: object) -> TerminalWait:
    return TerminalWait.model_validate(
        {
            "terminal_id": uuid.uuid4(),
            "opener": "ada@x.y",
            "rows": 24,
            "cols": 80,
            **fields,
        },
    )


def _terminal_serving(
    url: str,
    *shell: str,
    client: _Client | None = None,
    trax_env: dict[str, str] | None = None,
    shell_env: dict[str, str] | None = None,
    direct: PeerFactory | None = None,
) -> TerminalServing:
    return TerminalServing(
        name="box",
        server_url=url,
        credential=_CREDENTIAL,
        credential_client=lambda _key: client or _Client([]),
        trax_env=trax_env or {},
        shell_env=shell_env or {},
        shell=shell,
        direct=direct,
        run=_no_systemd,
    )


def _no_systemd(argv: Sequence[str]) -> tuple[int, str]:
    """Answer as a computer without systemd: no shell's host gets a scope."""
    del argv
    return 127, ""


async def _terminal_run(
    daemon: TerminalServing,
    opened: TerminalWait,
    *,
    resume: bool = False,
) -> None:
    await asyncio.to_thread(
        daemon.serve,
        opened,
        host_id=_HOST,
        instance=_INSTANCE,
        resume=resume,
    )


class _ScriptedPeer:
    """A peer that, once it has answered, plays the browser: switch the route, type."""

    def __init__(self) -> None:
        self.sent: list[tuple[Frame, bytes]] = []
        self.ice_servers: tuple[str, ...] = ()
        self.is_open = True

    async def accept(
        self,
        offer_sdp: str,
        *,
        ice_servers: tuple[str, ...],
        on_message: Callable[[bytes], None],
        on_close: Callable[[], None],
    ) -> str:
        del offer_sdp, on_close
        self.ice_servers = ice_servers
        loop = asyncio.get_running_loop()
        route = wire_terminals.encode_route(wire_terminals.ROUTE_DIRECT, 0)
        loop.call_soon(on_message, encode_frame(Frame.ROUTE, route))
        loop.call_soon(on_message, encode_frame(Frame.INPUT, b"go\n"))
        return "answer-sdp"

    def send(self, data: bytes) -> None:
        self.sent.append(decode_frame(data))

    async def close(self) -> None:
        self.is_open = False


class _FakeSocket:
    """A socket that answers the startup handshake as scripted."""

    def __init__(
        self,
        *,
        reply: bytes = encode_frame(Frame.ACK),
        send_error: ConnectionClosed | None = None,
        hang: bool = False,
        messages: tuple[bytes, ...] = (),
        closes: bool = False,
        end_after_output: bool = False,
        close_code: int | None = None,
    ) -> None:
        self.close_code = close_code
        """The code the server closed with, once ``closes`` ended the messages."""
        self.reply = reply
        self.send_error = send_error
        self.hang = hang
        self.closed = False
        self.waiting = asyncio.Event()
        self.received = threading.Event()
        self.sent: list[bytes] = []
        self.messages = messages
        self.closes = closes
        self.end_after_output = end_after_output
        self.output_sent = asyncio.Event()

    def __aiter__(self) -> _Messages:
        return _Messages(
            *self.messages,
            closes=self.closes,
            hold=not self.end_after_output,
            until=self.output_sent if self.end_after_output else None,
        )

    async def send(self, data: bytes) -> None:
        self.sent.append(data)
        if decode_frame(data)[0] is Frame.OUTPUT:
            self.output_sent.set()
        if self.send_error is not None:
            raise self.send_error

    async def recv(self) -> bytes:
        self.received.set()
        if self.hang:
            self.waiting.set()
            await asyncio.Event().wait()
        return self.reply

    async def close(self) -> None:
        self.closed = True


class _Connector:
    """Stands in for ``connect``: scripted outcomes, the last one repeating."""

    def __init__(self, *outcomes: _FakeSocket | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []
        self.urls: list[str] = []

    async def __call__(self, url: str, **kwargs: object) -> _FakeSocket:
        self.urls.append(url)
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _connector(
    monkeypatch: pytest.MonkeyPatch,
    *outcomes: _FakeSocket | Exception,
) -> _Connector:
    connector = _Connector(*outcomes)
    monkeypatch.setattr(terminal_serving, "connect", connector)
    return connector


async def _connect(
    opened: TerminalWait | None = None,
    *,
    resume: bool = False,
    **timing: float,
) -> object:
    daemon = _terminal_serving("http://box.invalid")
    return await daemon._connect(  # noqa: SLF001 -- The startup handshake the tests time.
        opened or _opened(),
        host_id=_HOST,
        instance=_INSTANCE,
        resume=resume,
        **timing,
    )


def _status(code: int) -> InvalidStatus:
    return InvalidStatus(Response(code, "x", Headers(), b""))


def _startup_log() -> str:
    path = state_dir() / "rekursiv-ai" / "trax" / "hosts" / "box.terminals.log"
    return path.read_text()


class _Messages:
    """The server's socket as it is read: scripted messages, then its end."""

    def __init__(
        self,
        *messages: str | bytes,
        closes: bool,
        hold: bool = False,
        until: asyncio.Event | None = None,
    ) -> None:
        self._messages = list(messages)
        self._closes = closes
        self._hold = hold
        self._until = until

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> str | bytes:
        if self._messages:
            return self._messages.pop(0)
        if self._closes:
            raise ConnectionClosed(None, None)
        if self._until is not None:
            await self._until.wait()
        if self._hold:
            await asyncio.Event().wait()
        raise StopAsyncIteration


def _unscoped(
    *,
    unit: str,
    memory_mb: int,
    argv: Sequence[str],
    runtime_sec: float | None = None,
) -> list[str]:
    if not unit.startswith("knowop-prepare-"):
        raise ValueError('Expected unit.startswith("knowop-prepare-").')
    if memory_mb != 256:
        raise ValueError("Expected memory_mb == 256.")
    if runtime_sec is None:
        raise ValueError("Expected runtime_sec is not None.")
    return list(argv)


class _SetOnceHeld(threading.Event):
    """A cancel that is clear when the mirrors' lock is taken, and set from then on."""

    def __init__(self) -> None:
        super().__init__()
        self.asked = 0

    @override
    def is_set(self) -> bool:
        self.asked += 1
        return self.asked > 1


def _folder(tmp_path: Path, *argv: str, minutes: int = 5) -> JobFolder:
    folder = JobFolder.create(
        tmp_path / "7",
        HostJobSpec(
            id=7,
            owner="jan@example.com",
            argv=list(argv),
            remote="https://github.com/o/r.git",
            ref="refs/heads/main",
            commit="a" * 40,
            gpus=0,
            memory_mb=1_024,
            minutes=minutes,
            label="",
        ),
    )
    folder.src.mkdir()
    return folder


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]
