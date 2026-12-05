"""Start a KnowOp worker with the stock file tools and explorer media."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import asyncio
import socket

from sagent.agent.agent import Agent
from sagent.agent.team import Team
from sagent.host.session import serve
from sagent.host.shared import host_gate
from sagent.host.wire import MAX_LINE_BYTES
from sagent.providers.catalog import ModelCatalog, default_provider
from sagent.tools.builtin import builders
from sagent.tools.remote import RemoteSession, saved, tls_link
from sagent.tools.types import ToolContext
from wesearch.fetch import FetchSession

from .media import Media


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sagent.tools.types import Tool


__all__ = ["main"]


def main() -> int:
    """Start the tool worker on its inherited socket."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip())
    _add_arguments(parser)
    asyncio.run(_run(cast(Flags, parser.parse_args())))
    return 0


class Flags(Protocol):
    """The arguments passed by sagent's child_host."""

    fd: int
    tools: str
    spill: Path


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--spill", type=Path, required=True)


async def _run(flags: Flags) -> None:
    home = Path.cwd()
    reader, writer = await asyncio.open_unix_connection(
        sock=socket.socket(fileno=flags.fd),
        limit=MAX_LINE_BYTES,
    )
    try:
        async with (
            ModelCatalog() as catalog,
            Team(catalog=catalog) as team,
            FetchSession() as fetch,
            RemoteSession(tuple(tls_link(r) for r in saved()), team=team) as remote,
        ):
            catalog.gate = fetch.gate = host_gate()
            built = {**builders(cwd=home, team=team, remote=remote), "Media": Media}
            new_context = partial(_context, home=home, spill=flags.spill, fetch=fetch)
            await serve(
                reader,
                writer,
                tools={name: built[name]() for name in flags.tools.split(",") if name},
                new_context=new_context,
                team=team,
                stand_in=partial(_stand_in, catalog=catalog, new_context=new_context),
            )
    finally:
        writer.close()


def _context(
    label: str,
    *,
    home: Path,
    spill: Path,
    fetch: FetchSession,
) -> ToolContext:
    return ToolContext(cwd=home, label=label, spill_dir=spill, fetch_session=fetch)


def _stand_in(
    tools: Sequence[Tool],
    *,
    catalog: ModelCatalog,
    new_context: Callable[[str], ToolContext],
) -> Agent:
    return Agent(
        model=catalog.model("default", current=catalog.name(default_provider())),
        tools=tools,
        tool_context=new_context(""),
    )
