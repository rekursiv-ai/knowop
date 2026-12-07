"""Tests for AppSend and AppRead as an agent calls them: through ``agent_tools``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final
from unittest.mock import Mock

import os

from sagent.agent.agent import Agent
from sagent.journal.types import UncategorizedToolResult
from sagent.model.scripted import ScriptedProvider, call, reply
from sagent.tools.types import ToolContext, settled
from treekle import PlainTree, from_plain

import pytest

from knowop.process.main import agent_tools
from knowop.tools.app_tools import APP_READ_TOOL, APP_SEND_TOOL, AppTools
from knowop.tools.canvas import CanvasTools
from knowop.tools.knowop import KnowOpTools
from knowop.tools.records import Records


if TYPE_CHECKING:
    from pathlib import Path

    from sagent.journal.types import ToolCall
    from sagent.tools.types import Tool


_THREAD: Final = "slack:C0GENERAL:1790000000.000001"

_OTHER: Final = "slack:C0GENERAL:1790000000.000002"

_CUT: Final = "[older messages cut to fit one result; a smaller limit reads fewer]\n"
"""The line AppRead puts first when it keeps only a thread's newest messages."""


def test_app_send_takes_agent_sends_names_and_app_read_a_thread() -> None:
    tools = _tools()

    assert _arguments(tools[APP_SEND_TOOL]) == (
        {"to", "content", "details"},
        ["to", "content"],
    )
    assert _arguments(tools[APP_READ_TOOL]) == (
        {"thread", "limit", "query", "cursor", "sort"},
        ["thread"],
    )


def test_both_tools_key_a_call_on_its_thread_and_name_it() -> None:
    """So sagent runs one thread's calls in order, and other threads' at once."""
    tools = _tools()
    send, read = tools[APP_SEND_TOOL], tools[APP_READ_TOOL]
    context = ToolContext()

    assert (
        send.serialize_key(context, {"to": _THREAD, "content": "a"})
        == read.serialize_key(context, {"thread": _THREAD})
        == f"app:{_THREAD}"
    )
    assert read.serialize_key(context, {"thread": _OTHER}) == f"app:{_OTHER}"
    assert send.summary({"to": _THREAD}) == f"AppSend {_THREAD}"
    assert read.summary({"thread": _THREAD}) == f"AppRead {_THREAD}"
    assert (send.summary({}), read.summary({})) == ("AppSend", "AppRead")


@pytest.mark.asyncio
async def test_app_read_passes_its_limit_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(monkeypatch, tmp_path, '#!/bin/sh\necho "$@"\n')

    result = await settled(
        _tools()[APP_READ_TOOL].call(ToolContext(), {"thread": _THREAD, "limit": 3}),
    )

    assert result.text() == f"read --limit 3 -- {_THREAD}\n"


@pytest.mark.asyncio
async def test_app_read_with_a_query_searches_as_the_bot_of_its_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The token the process holds for the thread goes on stdin, never in the call."""
    _on_path(monkeypatch, tmp_path, '#!/bin/sh\necho "$@"\ncat\n')
    app = AppTools()
    app.tokens[_THREAD] = "atok-1"

    result = await settled(
        _tools(app)[APP_READ_TOOL].call(
            ToolContext(),
            {"thread": _THREAD, "query": "from:<@U0DAN> loss", "limit": 2},
        ),
    )

    assert result.text() == (
        f"search --limit 2 --sort score -- {_THREAD} from:<@U0DAN> loss\natok-1"
    )


@pytest.mark.asyncio
async def test_app_send_answers_each_post_s_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(monkeypatch, tmp_path, "#!/bin/sh\ncat >/dev/null\necho 1.2\necho 1.3\n")

    result = await settled(
        _tools()[APP_SEND_TOOL].call(ToolContext(), {"to": _THREAD, "content": "a"}),
    )

    assert (result.state, result.text(), result.result) == (
        "done",
        "1.2\n1.3\n",
        UncategorizedToolResult(),
    )


@pytest.mark.asyncio
async def test_app_send_passes_its_details_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_path(monkeypatch, tmp_path, '#!/bin/sh\necho "$1" "$2"\ncat "$3"\n')

    result = await settled(
        _tools()[APP_SEND_TOOL].call(
            ToolContext(),
            {"to": _THREAD, "content": "the gist", "details": "the why"},
        ),
    )

    assert result.text() == "reply --details\nthe why"


def test_each_description_says_its_order_holds_in_the_foreground_alone() -> None:
    for each in _tools().values():
        if each.name in {APP_SEND_TOOL, APP_READ_TOOL}:
            assert "in the background" in each.description


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room", "kept"),
    [(2, 2), (6, 6)],
    ids=["the newest two fit", "all fit, exactly"],
)
async def test_app_read_of_a_long_thread_keeps_its_newest_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    room: int,
    kept: int,
) -> None:
    """Oldest first, so a cut keeps the end and says older ones went; none, no note."""
    # Each of its own length, and room to spare short of one more, so a cut counted
    # from the wrong end keeps another count and starts within a message.
    lines = [f"@dan (170000000{n}.000100): {'x' * 9 * n}\n" for n in range(1, 7)]
    _printing(monkeypatch, tmp_path, "".join(lines))
    cut = _CUT if kept < len(lines) else ""

    said = await _read(max_result_chars=len(cut) + len("".join(lines[-room:])) + 5)

    assert said == cut + "".join(lines[-kept:])


@pytest.mark.asyncio
async def test_app_read_keeps_the_end_of_a_newest_message_past_one_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    newest = f"@dan (1700000002.000100): {'x' * 500} NEWEST\n"
    _printing(monkeypatch, tmp_path, f"@dan (1700000001.000100): older\n{newest}")
    room = len(_CUT) + 100

    said = await _read(max_result_chars=room)

    assert said == _CUT + newest[-100:]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second", "order"),
    [
        (
            call(APP_SEND_TOOL, "b", to=_THREAD, content="second"),
            [f"reply {_THREAD} first", f"reply {_THREAD} second"],
        ),
        (
            call(APP_READ_TOOL, "b", thread=_THREAD),
            [f"reply {_THREAD} first", f"read {_THREAD}"],
        ),
        (
            call(APP_SEND_TOOL, "b", to=_OTHER, content="second"),
            [f"reply {_OTHER} second", f"reply {_THREAD} first"],
        ),
    ],
    ids=["two sends to one thread", "a send then a read", "two threads"],
)
async def test_one_replys_calls_to_a_thread_run_in_the_order_called(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    second: ToolCall,
    order: list[str],
) -> None:
    """The first waits for another call's line: a later call to its thread waits for
    it, so the first gives up after 30 ms; one to another thread runs meanwhile, and
    ends its wait, 5 s at most.
    """
    done = tmp_path / "done"
    polls = 500 if second.arguments.get("to") == _OTHER else 3
    _on_path(
        monkeypatch,
        tmp_path,
        '#!/bin/sh\ncontent="$(cat)"\n'
        'if [ "$content" = first ]; then\n'
        f"  for _ in $(seq {polls}); do [ -s {done} ] && break; sleep 0.01; done\n"
        "fi\n"
        f'echo "$1" "$3" $content >> {done}\n',
    )
    model = ScriptedProvider(
        replies=[
            reply(
                calls=[call(APP_SEND_TOOL, "a", to=_THREAD, content="first"), second],
            ),
            reply("answered"),
        ],
    )["scripted"]
    tools = _tools()

    async with Agent(
        model=model,
        tools=[tools[APP_SEND_TOOL], tools[APP_READ_TOOL]],
        tool_context=ToolContext(cwd=tmp_path),
    ) as agent:
        assert await agent.send("answer") == "answered"

    assert done.read_text().splitlines() == order


def _tools(app: AppTools | None = None) -> dict[str, Tool]:
    """Return each tool ``agent_tools`` gives, by name, the app tools among them."""
    made = agent_tools(
        CanvasTools(Mock(), canvas_id=None, settings={"type": "object"}),
        KnowOpTools(Mock(), session_id=None, records=Records("http://x", api_key="")),
        app=app or AppTools(),
        apps=True,
    )
    return {each.name: each for each in made}


def _arguments(made: Tool) -> tuple[set[str], list[str]]:
    """Return the names of the arguments ``made`` takes, and of those it requires."""
    schema = from_plain(made.schema, dict[str, PlainTree])
    properties = from_plain(schema["properties"], dict[str, PlainTree])
    return set(properties), from_plain(schema["required"], list[str])


async def _read(*, max_result_chars: int) -> str:
    """Call AppRead on the thread as an agent whose one result holds ``max_result_chars``."""
    result = await settled(
        _tools()[APP_READ_TOOL].call(
            ToolContext(max_result_chars=max_result_chars),
            {"thread": _THREAD},
        ),
    )
    return "".join(str(each) for each in result.stdout)


def _printing(monkeypatch: pytest.MonkeyPatch, folder: Path, text: str) -> None:
    """Put a ``chat-thread`` on ``PATH`` that prints ``text``."""
    printed = folder / "printed"
    printed.write_text(text)
    _on_path(monkeypatch, folder, f"#!/bin/sh\ncat {printed}\n")


def _on_path(monkeypatch: pytest.MonkeyPatch, folder: Path, body: str) -> None:
    """Put a ``chat-thread`` holding ``body`` first on ``PATH``."""
    path = folder / "chat-thread"
    path.write_text(body)
    path.chmod(0o700)
    monkeypatch.setenv("PATH", os.pathsep.join([str(folder), "/usr/bin", "/bin"]))


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
