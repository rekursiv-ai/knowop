"""Test the executable wiring of the KnowOp media worker."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock

import socket
import sys

from sagent.agent.agent import Agent
from sagent.providers.catalog import ModelCatalog
from sagent.tools.read import Read
from sagent.tools.types import Tool, ToolContext

import pytest

from knowop.connect.media_worker import worker
from knowop.connect.tool_serving import scrubbed_host


@pytest.mark.asyncio
async def test_media_workers_start_from_knowop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    start = AsyncMock()
    monkeypatch.setattr("sagent.host.server.child_host", start)
    monkeypatch.setenv("TRAX_TOKEN", "secret")

    await scrubbed_host(("Read", "Media"), tmp_path)

    called = start.await_args
    assert called is not None
    command = cast(tuple[str, ...], called.kwargs["command"])
    assert command[-2:] == ("-m", __package__)
    assert "TRAX_TOKEN" in command
    assert called.args == (("Read", "Media"), tmp_path)


def test_start_registers_only_the_requested_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = AsyncMock()
    monkeypatch.setattr(worker, "serve", served)
    monkeypatch.chdir(tmp_path)
    client, child = socket.socketpair()
    with client, child:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "worker",
                "--fd",
                str(child.detach()),
                "--tools",
                "Read,Media",
                "--spill",
                str(tmp_path),
            ],
        )
        assert worker.main() == 0
    called = served.await_args
    assert called is not None
    tools = cast(Mapping[str, Tool], called.kwargs["tools"])
    assert {key: tool.name for key, tool in tools.items()} == {
        "Read": "Read",
        "Media": "Media",
    }
    new_context = cast(Callable[[str], ToolContext], called.kwargs["new_context"])
    assert new_context("test").cwd == tmp_path.resolve()


def test_a_worker_stand_in_uses_the_host_default_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = Mock(spec=Agent)
    model = Mock()
    built = Mock(return_value=agent)
    context = ToolContext()
    named = Mock(return_value="chosen")
    selected = Mock(return_value=model)
    catalog = Mock(spec=ModelCatalog, model=selected)
    catalog.configure_mock(name=named)
    monkeypatch.setattr(worker, "default_provider", lambda: "provider")
    monkeypatch.setattr(worker, "Agent", built)
    tools = [Read()]

    assert (
        worker._stand_in(tools, catalog=catalog, new_context=lambda _: context) is agent
    )

    named.assert_called_once_with("provider")
    selected.assert_called_once_with("default", current="chosen")
    built.assert_called_once_with(model=model, tools=tools, tool_context=context)


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
