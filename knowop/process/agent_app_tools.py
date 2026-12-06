"""AppSend and AppRead as the agent process's tools: sagent class tools over AppTools.

Each wraps one method of :class:`~knowop.tools.app_tools.AppTools`,
which imports no agent framework; this module lives in the agent process's folder,
the one the public client lets import sagent. Both key their calls on the thread
(``serialize_key``), so sagent runs one thread's calls in the order the model made
them and other threads' at once. sagent orders no call run in the background, so
neither tool's order covers one; each description says so.

Typical usage example:

  app = AppTools()
  tools = [AppSend(app=app), AppRead(app=app)]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated

from sagent.journal.types import UncategorizedToolResult
from sagent.tools.display import ToolDisplay
from sagent.tools.types import (
    Arg,
    ToolOutput,
    ToolStreamingResult,
    json_schema,
    parse,
    whole_output,
)

from knowop.tools.app_tools import (
    APP_READ_DESCRIPTION,
    APP_READ_TOOL,
    APP_SEND_DESCRIPTION,
    APP_SEND_TOOL,
    AppTools,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sagent.tools.types import ToolContext
    from treekle import PlainTree


__all__ = ["AppRead", "AppSend"]


type _Answer = ToolOutput[UncategorizedToolResult, str, str]
"""What either tool answers: the text ``chat-thread`` printed."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AppSend:
    """Post in a thread of an external app."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Arguments:
        """What the model passes."""

        to: Annotated[str, "The thread's id, such as slack:C0123ABC:1700000000.000100."]
        content: Annotated[str, "The message, in Markdown."]

    name = APP_SEND_TOOL
    description = APP_SEND_DESCRIPTION
    schema = json_schema(Arguments)

    app: AppTools = field(repr=False)
    """Runs ``chat-thread``."""

    display: ToolDisplay = field(default=ToolDisplay())

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        """Return ``AppSend <thread>``; the name alone when it names none."""
        thread = arguments.get("to")
        return self.name if thread is None else f"{self.name} {thread}"

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str:
        """Return the thread's key, which AppRead's calls to it share."""
        del context
        return _thread_key(arguments.get("to"))

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[UncategorizedToolResult, str, str]:
        """Post ``content`` in thread ``to``; answer each post's id."""
        return whole_output(self._run(context, arguments))

    async def _run(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> _Answer:
        a = parse(arguments, AppSend.Arguments)
        return _answer(context, await self.app.send(to=a.to, content=a.content))


@dataclass(frozen=True, slots=True, kw_only=True)
class AppRead:
    """Read a thread of an external app."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Arguments:
        """What the model passes."""

        thread: Annotated[
            str,
            "The thread's id, such as slack:C0123ABC:1700000000.000100.",
        ]
        limit: Annotated[
            int,
            "The newest messages to print; 0 for the app's own page.",
            Arg(minimum=0),
        ] = 0

    name = APP_READ_TOOL
    description = APP_READ_DESCRIPTION
    schema = json_schema(Arguments)

    app: AppTools = field(repr=False)
    """Runs ``chat-thread``."""

    display: ToolDisplay = field(default=ToolDisplay())

    def summary(self, arguments: Mapping[str, PlainTree]) -> str:
        """Return ``AppRead <thread>``; the name alone when it names none."""
        thread = arguments.get("thread")
        return self.name if thread is None else f"{self.name} {thread}"

    def serialize_key(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> str:
        """Return the thread's key, which AppSend's calls to it share."""
        del context
        return _thread_key(arguments.get("thread"))

    def call(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> ToolStreamingResult[UncategorizedToolResult, str, str]:
        """Read ``thread``; answer its newest messages that fit one result."""
        return whole_output(self._run(context, arguments))

    async def _run(
        self,
        context: ToolContext,
        arguments: Mapping[str, PlainTree],
    ) -> _Answer:
        a = parse(arguments, AppRead.Arguments)
        said = await self.app.read(thread=a.thread, limit=a.limit, context=context)
        return _answer(context, said)


# A key no other tool's matches: a path, ``parent`` or ``*``.
def _thread_key(thread: PlainTree) -> str:
    """Return the key both tools' calls to ``thread`` share."""
    return f"app:{thread}"


def _answer(context: ToolContext, said: str) -> _Answer:
    """Return ``said`` as the call's answer, cut to what one result holds."""
    text, _ = context.fit([said])
    return ToolOutput(stdout=(text,), result=UncategorizedToolResult())
