"""Tests for AppSend and AppRead: what they run, what they hand on stdin, what they say.

No agent framework here: this module ships in the public client, whose export names
sagent's agent nowhere but ``process/``. The tools as an agent calls them, through
``agent_tools``, are tested in ``process/main_test.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partialmethod
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import asyncio
import os

from trackinizer.lib.posix.child import Child

import pytest

from knowop.tools.app_tools import APP_READ_DESCRIPTION, APP_SEND_DESCRIPTION, AppTools


if TYPE_CHECKING:
    from collections.abc import Iterable


_THREAD: Final = "slack:C0GENERAL:1790000000.000001"

_ECHO: Final = """#!/bin/sh
printf 'argv:'; printf ' [%s]' "$@"; printf '\\nstdin:'; cat
"""
"""A ``chat-thread`` that says the words and the stdin it was handed."""

_EXITED: Final = Child.exited
"""How a child is waited for, kept before a test makes that wait run out of time."""

_CUT: Final = "[older messages cut to fit one result; a smaller limit reads fewer]\n"
"""The line AppRead puts first when it keeps only a thread's newest messages."""

_MESSAGES: Final = (
    f"@ann (1790000000.000001): one, the oldest, {'o' * 80}\n",
    "@bo (1790000000.000002): two, of two lines\n  the second of them\n",
    "@cy (1790000000.000003): three, the newest\n  [file: run.log, text/plain, 9 bytes]\n",
)
"""A thread as ``chat-thread read`` prints it: each message, its further lines indented."""

_SEND: Final = "send"

_READ: Final = "read"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thread", "limit", "argv"),
    [
        (_THREAD, 5, f"[read] [--limit] [5] [--] [{_THREAD}]"),
        (_THREAD, 0, f"[read] [--] [{_THREAD}]"),
        ("--help", 0, "[read] [--] [--help]"),
    ],
    ids=["a limit", "no limit", "a thread spelled as an option"],
)
async def test_app_read_runs_chat_thread_with_its_options_then_the_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    thread: str,
    limit: int,
    argv: str,
) -> None:
    """The thread follows ``--``: one spelled ``--help`` is a thread, never an option."""
    _on_path(monkeypatch, tmp_path, _ECHO)

    said = await AppTools().read(thread=thread, limit=limit, context=_Room())

    assert said == f"argv: {argv}\nstdin:"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room", "said"),
    [
        (
            len(_CUT) + len(_MESSAGES[1]) + len(_MESSAGES[2]),
            _CUT + _MESSAGES[1] + _MESSAGES[2],
        ),
        (
            len(_CUT) + len("  the second of them\n") + len(_MESSAGES[2]),
            _CUT + _MESSAGES[2],
        ),
        (len("".join(_MESSAGES)), "".join(_MESSAGES)),
        (len(_CUT) + 30, _CUT + _MESSAGES[2][-30:]),
    ],
    ids=[
        "the newest two fit",
        "room ends in a message",
        "all fit, exactly",
        "the newest alone is too long",
    ],
)
async def test_app_read_keeps_the_newest_whole_messages_that_fit_one_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    room: int,
    said: str,
) -> None:
    """Cut between messages, never in one, but one past a result alone; its end kept."""
    printed = tmp_path / "printed"
    printed.write_text("".join(_MESSAGES))
    _on_path(monkeypatch, tmp_path, f"#!/bin/sh\ncat {printed}\n")

    answer = await AppTools().read(thread=_THREAD, context=_Room(chars=room))

    assert answer == said


@pytest.mark.asyncio
async def test_app_read_names_no_limit_unless_given_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(monkeypatch, tmp_path, _ECHO)

    said = await AppTools().read(thread=_THREAD, context=_Room())

    assert said == f"argv: [read] [--] [{_THREAD}]\nstdin:"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limit", "cursor", "sort", "options"),
    [
        (0, "", "score", "[--sort] [score]"),
        (5, "Q1", "timestamp", "[--limit] [5] [--cursor] [Q1] [--sort] [timestamp]"),
    ],
    ids=["the defaults", "every option"],
)
async def test_app_search_hands_the_threads_token_on_stdin_never_in_argv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    limit: int,
    cursor: str,
    sort: Literal["score", "timestamp"],
    options: str,
) -> None:
    """The latest token the gateway handed for the thread; a query is no option."""
    _on_path(monkeypatch, tmp_path, _ECHO)
    app = AppTools()
    app.tokens.update({_THREAD: "atok-old"})
    app.tokens.update({_THREAD: "atok-1", "slack:C0OTHER:1.2": "atok-2"})

    said = await app.search(
        thread=_THREAD,
        query="-h from:<@U0DAN>",
        limit=limit,
        cursor=cursor,
        sort=sort,
    )

    assert said == (
        f"argv: [search] {options} [--] [{_THREAD}] [-h from:<@U0DAN>]\nstdin:atok-1"
    )


@pytest.mark.asyncio
async def test_app_search_of_a_thread_with_no_token_asks_to_be_mentioned_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process started since the thread's last mention holds no token for it."""
    _on_path(monkeypatch, tmp_path, "#!/bin/sh\necho ran > ran\n")

    with pytest.raises(RuntimeError, match="mention me again to search") as refused:
        _ = await AppTools().search(thread=_THREAD, query="loss")

    assert _THREAD in str(refused.value)
    assert not (tmp_path / "ran").exists()


@pytest.mark.asyncio
async def test_a_token_slack_refuses_says_to_mention_again_and_is_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slack's ``invalid_action_token``: expired, or never this app's."""
    calls = tmp_path / "calls"
    _on_path(
        monkeypatch,
        tmp_path,
        f"#!/bin/sh\necho x >> {calls}\n"
        "echo 'Error: Slack answered invalid_action_token' >&2\nexit 1\n",
    )
    app = AppTools()
    app.tokens[_THREAD] = "atok-expired"

    with pytest.raises(RuntimeError) as refused:
        _ = await app.search(thread=_THREAD, query="loss")

    assert str(refused.value) == (
        "chat-thread exited 1: Error: Slack answered invalid_action_token. Slack "
        "refused the thread's action token, which may have expired: mention me "
        "again to search."
    )
    assert calls.read_text() == "x\n"


@pytest.mark.asyncio
async def test_any_other_search_refusal_is_said_as_chat_thread_said_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(
        monkeypatch,
        tmp_path,
        "#!/bin/sh\necho 'Error: Rate limited by slack' >&2\nexit 1\n",
    )
    app = AppTools()
    app.tokens[_THREAD] = "atok-1"

    with pytest.raises(RuntimeError) as refused:
        _ = await app.search(thread=_THREAD, query="loss")

    assert str(refused.value) == "chat-thread exited 1: Error: Rate limited by slack"


@pytest.mark.asyncio
@pytest.mark.parametrize("to", [_THREAD, "-h"], ids=["a thread", "spelled -h"])
async def test_app_send_hands_the_content_on_stdin_never_in_argv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    to: str,
) -> None:
    _on_path(monkeypatch, tmp_path, _ECHO)
    content = "--limit 'done' $(rm -rf ~)\nsecond line"

    said = await AppTools().send(to=to, content=content)

    assert said == f"argv: [reply] [--] [{to}] [-]\nstdin:{content}"


@pytest.mark.asyncio
async def test_app_send_hands_its_details_in_a_file_gone_once_it_ran(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Details, as long as content, stay out of argv; stdin carries the content."""
    _on_path(
        monkeypatch,
        tmp_path,
        "#!/bin/sh\n"
        'printf \'%s %s %s %s %s\\n\' "$1" "$2" "$4" "$5" "$6"\n'
        "printf '%s\\n' \"$3\"\n"
        "cat \"$3\"; printf '\\nstdin:'; cat\n",
    )

    said = await AppTools().send(
        to=_THREAD,
        content="the gist",
        details="--why $(rm -rf ~)\nsecond line",
    )

    words, path, rest = said.split("\n", 2)
    assert words == f"reply --details -- {_THREAD} -"
    assert rest == "--why $(rm -rf ~)\nsecond line\nstdin:the gist"
    # Named for its maker, so a leftover in the temp folder says whose it is.
    assert Path(path).name.startswith("app-tools-")
    assert not await asyncio.to_thread(Path(path).exists)


@pytest.mark.asyncio
async def test_output_that_is_not_utf8_is_read_with_its_bad_bytes_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(monkeypatch, tmp_path, "#!/bin/sh\nprintf 'ok \\377'\n")

    said = await AppTools().send(to=_THREAD, content="hi")

    assert said == "ok \ufffd"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [_SEND, _READ])
@pytest.mark.parametrize(
    ("body", "timeout_sec", "said"),
    [
        (
            (
                "#!/bin/sh\necho 'Error: botToken is required. Set SLACK_BOT_TOKEN.' >&2\n"
                "exit 1\n"
            ),
            10.0,
            "chat-thread exited 1: Error: botToken is required. Set SLACK_BOT_TOKEN.",
        ),
        (
            "#!/bin/sh\nexec sleep 30\n",
            0.02,
            "chat-thread did not finish within 0.02 s, so it was stopped.",
        ),
        (
            "#!/no/such/shell\n",
            10.0,
            "chat-thread could not run at {command}: No such file or directory",
        ),
        ("", 10.0, "chat-thread is not on PATH, so nothing was sent or read."),
    ],
    ids=["nonzero exit", "timeout", "launch failure", "not on PATH"],
)
async def test_a_failure_of_either_tool_is_raised_as_the_calls_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    body: str,
    timeout_sec: float,
    said: str,
) -> None:
    """Raised, it reaches the model as a failed call, never as a post that happened."""
    command = _on_path(monkeypatch, tmp_path, body)

    with pytest.raises(RuntimeError) as failed:
        _ = await _act(AppTools(timeout_sec=timeout_sec), name)

    assert str(failed.value) == said.format(command=command)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("then", "why"),
    [
        ("exit 1", "chat-thread exited 1: refused"),
        (
            # Its output closed, so the call has read all of it when its time runs out.
            "exec sleep 30 >&- 2>&-",
            "chat-thread did not finish within 10 s, so it was stopped.",
        ),
    ],
    ids=["nonzero exit", "timeout"],
)
async def test_a_failed_send_names_each_post_it_printed_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    then: str,
    why: str,
) -> None:
    """A retry must not post them again; of the rest nothing is known."""
    _on_path(
        monkeypatch,
        tmp_path,
        f"#!/bin/sh\necho confirmed-1\necho confirmed-2\necho refused >&2\n{then}\n",
    )
    if then.startswith("exec sleep"):
        _out_of_time_at_the_wait(monkeypatch)

    with pytest.raises(RuntimeError) as failed:
        _ = await AppTools(timeout_sec=10.0).send(to=_THREAD, content="hi")

    assert str(failed.value) == (
        f"{why} Before it stopped it printed confirmed-1 confirmed-2; what became of "
        "the rest is unknown."
    )


@pytest.mark.asyncio
async def test_a_call_past_its_time_stops_what_chat_thread_started_too(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its whole process group, waited out: a child it left would outlive the call."""
    started = tmp_path / "started"
    _on_path(
        monkeypatch,
        tmp_path,
        f"#!/bin/sh\nsleep 30 >/dev/null 2>&1 &\necho $! > {started}\n"
        "exec sleep 30 >&- 2>&-\n",
    )
    _out_of_time_at_the_wait(monkeypatch)

    with pytest.raises(RuntimeError, match="did not finish within 10 s"):
        _ = await AppTools(timeout_sec=10.0).read(thread=_THREAD, context=_Room())

    with pytest.raises(ProcessLookupError):
        os.kill(int(started.read_text()), 0)


# The end, as a thread prints oldest first and a refusal last.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "kept"),
    [
        (0, "[truncated 4 bytes]\n456789abcdefoooo"),
        (
            1,
            (
                "chat-thread exited 1: [truncated 4 bytes]\n456789abcdefeeee Before it "
                "stopped it printed (cut) 456789abcdefoooo; what became of the rest is "
                "unknown."
            ),
        ),
    ],
    ids=["stdout", "stderr"],
)
async def test_each_stream_keeps_its_end_to_its_cap_and_says_what_it_dropped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    kept: str,
) -> None:
    _on_path(
        monkeypatch,
        tmp_path,
        "#!/bin/sh\nprintf 0123456789abcdefoooo\nprintf 0123456789abcdefeeee >&2\n"
        f"exit {code}\n",
    )
    app = AppTools(output_bytes=16, error_bytes=16)

    if code:
        with pytest.raises(RuntimeError) as failed:
            _ = await app.send(to=_THREAD, content="hi")
        answer = str(failed.value)
    else:
        answer = await app.send(to=_THREAD, content="hi")

    assert answer == kept


_SIZE: Final = 256 * 1024
"""Past the pipe's 64 KiB and the 128 KiB asyncio reads ahead of a stream no one reads
(twice ``Child.start``'s ``limit``), which would otherwise hide a child's block."""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_bytes", "said"),
    [(1 << 20, "o" * _SIZE), (16, f"[truncated {_SIZE - 16} bytes]\n" + "o" * 16)],
    ids=["under the cap", "far past the cap"],
)
async def test_both_streams_drain_at_once_past_a_pipes_buffer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_bytes: int,
    said: str,
) -> None:
    """Read one stream after the other, or stop at the cap, and the child blocks."""
    _on_path(
        monkeypatch,
        tmp_path,
        f"#!/bin/sh\nhead -c {_SIZE} /dev/zero | tr '\\0' e >&2\n"
        f"head -c {_SIZE} /dev/zero | tr '\\0' o\n",
    )

    answer = await AppTools(timeout_sec=5.0, output_bytes=output_bytes).read(
        thread=_THREAD,
        context=_Room(),
    )

    assert answer == said


@pytest.mark.asyncio
async def test_content_past_a_pipes_buffer_goes_whole_on_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(monkeypatch, tmp_path, "#!/bin/sh\nwc -c\n")
    content = "a" * (70 * 1024)

    answer = await AppTools(timeout_sec=5.0).send(to=_THREAD, content=content)

    assert answer.strip() == str(len(content))


@pytest.mark.asyncio
async def test_a_command_that_exits_before_reading_its_content_is_said(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its refusal is the error: the content's write, cut off, is no error of its own."""
    _on_path(monkeypatch, tmp_path, "#!/bin/sh\necho refused >&2\nexit 2\n")

    with pytest.raises(RuntimeError) as failed:
        _ = await AppTools(timeout_sec=5.0).send(to=_THREAD, content="a" * (1 << 20))

    assert str(failed.value) == "chat-thread exited 2: refused"


def test_each_description_says_how_it_differs_from_agent_send() -> None:
    for description in (APP_SEND_DESCRIPTION, APP_READ_DESCRIPTION):
        assert "slack:<channel>:<root ts>" in description
    assert "AgentSend" in APP_SEND_DESCRIPTION
    assert "`user`" in APP_SEND_DESCRIPTION
    # The overflow of a fold is the model's to expect: it posts as more messages.
    assert "`details`" in APP_SEND_DESCRIPTION
    assert "Read more" in APP_SEND_DESCRIPTION
    assert "messages after it" in APP_SEND_DESCRIPTION
    # Measured: a fold shows no table, quote or rule, so the model must not use one.
    assert "no tables or quotes" in APP_SEND_DESCRIPTION


@dataclass(frozen=True, slots=True, kw_only=True)
class _Room:
    """A caller whose one result holds ``chars``, cut as sagent's are.

    Whole units while they fit, the first cut mid-way when it alone does not; sagent's
    own ``ToolContext`` is ``process/``'s to test with (``agent_app_tools_test``).
    """

    chars: int = 1 << 20

    def fit(
        self,
        units: Iterable[str],
        *,
        reserve: int = 0,
        cap: int = 0,
    ) -> tuple[str, int]:
        """Join ``units`` while they fit in ``chars`` less ``reserve``."""
        del cap
        budget = max(1, self.chars - reserve)
        kept: list[str] = []
        for unit in units:
            if not kept and len(unit) > budget:
                kept.append(
                    f"{unit[:budget]}\n... ({len(unit) - budget:,} chars omitted)",
                )
                break
            if sum(map(len, kept)) + len(unit) > budget:
                break
            kept.append(unit)
        return "".join(kept), len(kept)


# An empty ``body`` puts none there: ``PATH`` then holds the system's folders alone,
# where no ``chat-thread`` is.
# A real deadline short enough for a test races a loaded host, which may not even have
# started the fake by then: the call's time runs out instead where it waits for the
# fake to exit, once it has read all the fake printed.
def _out_of_time_at_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the call's first wait for ``chat-thread`` to exit run out of time."""
    monkeypatch.setattr(Child, "exited", partialmethod(_out_of_time_once, waits=[]))


async def _out_of_time_once(
    child: Child,
    *,
    waits: list[Child],
    poll_sec: float = 0.01,
) -> int:
    """Raise as a deadline does at the first wait in ``waits``; wait as usual after."""
    if not waits:
        waits.append(child)
        raise TimeoutError
    return await _EXITED(child, poll_sec=poll_sec)


def _on_path(monkeypatch: pytest.MonkeyPatch, folder: Path, body: str) -> str:
    """Put a ``chat-thread`` holding ``body`` first on ``PATH``; return its path."""
    path = folder / "chat-thread"
    if body:
        path.write_text(body)
        path.chmod(0o700)
    monkeypatch.setenv("PATH", os.pathsep.join([str(folder), "/usr/bin", "/bin"]))
    return os.fspath(path)


async def _act(app: AppTools, name: str) -> str:
    """Call ``app``'s ``name`` method with arguments of its shape."""
    if name == _SEND:
        return await app.send(to=_THREAD, content="hi")
    return await app.read(thread=_THREAD, context=_Room())


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
