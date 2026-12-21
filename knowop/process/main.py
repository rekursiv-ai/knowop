"""The entry point of the agent process: one session's sagent, live in Trackinizer.

``knowop run`` at a terminal runs sagent's own agent in this process, with sagent's
screen; with no screen (``--headless``, or no terminal) it starts the agent through
this computer's daemon, as ``--on`` this host does, prints its session's id and
returns, so the agent outlives whatever ran the command. The process that serves
the agent, the screen's or the daemon's start, makes its session live: each event
and the agent's state go up the session's socket, its journal goes up as records,
and what a person sends from Chat comes down the socket into the runtime, as a key
typed at the screen does.
A slash line runs on the one ``Commands`` the screen runs typed lines on, so the
terminal and Chat each show what the other ran.

``knowop run [KNOWOP FLAGS] -- [SAGENT ARGUMENTS]``, as ``command.py`` reads it; a
daemon's start is ``knowop run --serve URL [--time TIME] -- [SAGENT FLAGS]``, the
``ServeSession`` on stdin. A new session begins a chat, as one started in Chat does,
so the app shows and drives it as any chat; it is opened only once both halves of
the command hold and, here, once sagent has built its agent from them, so a mistyped
command leaves no session behind. An action of sagent's (``-- login ...``) runs here
as sagent's own command and opens none.

Every start reads the session's own row, which names its chat; a chat's start reads
the chat's head, and a copy's, its source's too: its agent's system prompt then names
the chat it was copied from (``assets/fork.md``).

A start the server placed for a remote agent opens without sagent's own daemon, which
would otherwise start beside each agent and stay, and runs only the slash lines
``remote_commands.py`` lists.
A run prints the session's id alone as its first line on stdout, once the server
has its ``Hello``. A run started from here has the server place its chat in a
workspace and a canvas, by the canvas it was started from (``TRAX_CANVAS``) and, on
this computer, the checkout it starts in; a screen's is placed before it starts, and
its tools read where in ``TRAX_WORKSPACE`` and ``TRAX_CANVAS``; a daemon's start,
once its agent is up. ``--name`` names the chat's tab and opens it: a name another
tab has is refused before a session opens, and a named run whose chat cannot be
placed exits 1. An unnamed one that cannot be placed runs unplaced.

Exit codes: 0 after a stop, its time limit, a screen's quit or a ``/quit``, and
once a daemon's start has its agent up; 1 for a start error, a refused key, a revoked host,
a session that is gone or a journal it cannot write; 2 for a refused command; 3 when another process holds the
session, continued it elsewhere, or holds its journal; 4 when a daemon's start went
10 minutes without its socket; 130 on Ctrl+C or SIGTERM. An action exits as sagent's
command does.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypedDict, cast
from uuid import UUID, uuid4

import asyncio
import contextlib
import ctypes
import logging
import math
import os
import re
import resource
import subprocess
import sys

from sagent.agent.agent import Agent
from sagent.journal.jsonl import JournalInUseError
from sagent.journal.types import (
    AgentMessage,
    Attachment,
    Cancelled,
    Failed,
    Outcome,
    Succeeded,
    ToolMessage,
    UncategorizedRecord,
    UncategorizedToolResult,
    now_timestamp,
    pairings,
)
from sagent.model.exceptions import UnknownProviderError
from sagent.providers.catalog import ModelCatalog, cache_key, listings, successor
from sagent.runtime import types
from sagent.runtime.types import SessionCompacted
from sagent.tools.agent_spawn import AgentSpawn
from sagent.tools.function import tool
from sagent.tools.recall import Recall
from sagent.tools.remote import RemoteTool
from sagent.tools.types import ToolOutput
from sagent.tui.main import StartError, opened, parse_flags, run, signals
from sagent.tui.prompt import Panes
from sagent.tui.render import error_text
from sagent.tui.slash import Commands
from sagent.tui.types import CommandOutput
from trackinizer.client.client import Client
from trackinizer.client.conversation import PartReader
from trackinizer.client.errors import ClientError
from trackinizer.client.session_socket import (
    GAVE_UP,
    SessionSocket,
    SocketClient,
    SocketClosedError,
)
from trackinizer.client.session_upload import PartUploader
from trackinizer.lib.userdirs import data_dir
from trackinizer.trax.canvas import canvas_from_env
from trackinizer.wire.refs import UuidRef
from trackinizer.wire.wire_science_chat import (
    CHAT_PATH,
    chat_conversation_id,
    chat_session_id,
)
from trackinizer.wire.wire_session_relay import (
    SESSION_PROCESS_PATH,
    Command,
    Hello,
    ProcessSpec,
    ServeSession,
    remote_flags_refused,
)
from trackinizer.wire.wire_sessions import SessionStart
from trackinizer.wire.wire_terminals import (
    CLOSE_ENDED,
    CLOSE_HOST_REVOKED,
    CLOSE_REFUSED,
    CLOSE_TAKEN_OVER,
)
from treekle import ReadError, from_plain

from knowop.agent.errors import LossyConversionError, NotResumableError
from knowop.agent.placement import place_run, placement_env
from knowop.agent.resume import session_journal
from knowop.hosts import host_name
from knowop.process.agent_app_tools import AppRead, AppSend
from knowop.process.codec import input_message, told_canvas, told_tokens
from knowop.process.command import is_action, parse_run, run_parser, sagent_command
from knowop.process.host_follower import HostFollower, HostLister
from knowop.process.publisher import Publisher
from knowop.process.remote_commands import REMOTE_AGENT
from knowop.process.server_relay import AgentMessenger, ServerRelay
from knowop.process.start import appended, slurm_time, start_args, started_process
from knowop.service import knowop_version
from knowop.skill_merge import SKILL_DIRS, merged
from knowop.tools.app_tools import AppTools
from knowop.tools.canvas import (
    CANVAS_DESCRIPTION,
    CANVAS_TOOL,
    CanvasClient,
    CanvasTools,
    Picture,
    agent_settings,
    with_settings,
)
from knowop.tools.knowop import (
    KNOWOP_DESCRIPTION,
    KNOWOP_TOOL,
    KnowOpClient,
    KnowOpTools,
)
from knowop.tools.records import Records


if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Collection,
        Coroutine,
        Iterable,
        Sequence,
    )
    from datetime import timedelta

    from sagent.agent.team import Team
    from sagent.journal.types import SessionRecord
    from sagent.model.capability import ThinkingEffort
    from sagent.tools.types import Tool
    from sagent.tui.main import OpenAgent
    from sagent.tui.slash import Allowed
    from trackinizer.trax.profile import Profile
    from trackinizer.wire.refs import Ref
    from trackinizer.wire.wire_session_relay import Input
    from treekle import PlainTree

    from knowop.agent.resume import JournalChoice
    from knowop.process.command import Flags


__all__ = [
    "KNOWOP_EFFORT",
    "KNOWOP_MODELS",
    "Receipts",
    "ServeClient",
    "agent_tools",
    "delivering",
    "first_done",
    "main",
    "model_default",
    "serve",
]


KNOWOP_MODELS: Final = ("opus+medthink", "astra+medthink")
"""The models every agent knowop starts runs on, the first its provider serves, until
its session picks another: each its family's newest, as sagent's roles name a family,
so none can go stale. One value, which a person's stored preference is to replace."""

KNOWOP_EFFORT: Final[ThinkingEffort] = "medium"
"""The thinking effort an agent knowop starts runs at where its provider serves none
of :data:`KNOWOP_MODELS`, on sagent's default model, where that offers it."""

_GIVE_UP_SEC: Final = 600.0
"""How long a headless process runs without its socket before it ends itself."""

_STOPPED_SEC: Final = 30.0
"""How long a stopped process halts its turn and uploads before it ends."""

SPAWN: Final = "/spawn"
"""The slash line Chat's + sends: ``/spawn LABEL`` on its first line, then the agent's
prompt as the person wrote it. The root spawns ``LABEL`` on it as its AgentSpawn does,
with no turn of its model: ``LABEL`` joins the team, or an error says why not, its
``command`` ``/spawn LABEL`` (``/spawn`` where no label reads)."""

_FORK: Final = (files(__package__) / "assets" / "fork.md").read_text(encoding="utf-8")
"""What a copy's agent is told of the chat it was copied from, its ``{seq}`` to fill."""

_SPAWN_USAGE: Final = f"Usage: {SPAWN} LABEL, then its prompt on the lines below."

_SPAWN_LINE: Final = re.compile(rf"{SPAWN}(?=[ \n]|\Z)")
"""Whether a slash line is a ``/spawn``: ``/spawn``, then a space, a newline or no more."""

_EXITS: Final = {
    CLOSE_ENDED: 0,
    CLOSE_REFUSED: 1,
    CLOSE_HOST_REVOKED: 1,
    CLOSE_TAKEN_OVER: 3,
    GAVE_UP: 4,
}
"""The exit code for each way the session's socket closes for good."""

logger = logging.getLogger(__name__)


def main(argv: Sequence[str], *, profile: Profile | None) -> int:
    """Run one session's agent process until it ends, or one of sagent's actions.

    Args:
      argv: What follows ``knowop run``: knowop's flags, then ``--`` and sagent's.
      profile: The saved server and key it reports to; ``None`` when a daemon
        started it, which hands it both, and for an action, which reaches none.

    Returns:
      code: 0 after a stop or a quit; 1 for a start error, a refused key or a
        session that is gone; 3 when another process holds the session; 4 when a
        daemon's start ran too long without its socket; an action's own code.

    """
    _raise_open_files_limit()
    flags, args = parse_run(run_parser(), argv)
    if is_action(args):
        return _ran_here(args)
    if flags.serve is not None:
        return _served(flags.serve, args, time_limit=flags.time_limit)
    if profile is None:
        sys.stderr.write("Error: knowop run needs a profile; run knowop login.\n")
        return 1
    if flags.login_host and flags.on is None:
        sys.stderr.write(
            "Error: no host answers another's model calls yet; --login-host needs --on.\n",
        )
        return 1
    with Client(profile.url, author=profile.author, api_key=profile.api_key) as client:
        try:
            stop = None if flags.stop is None else _session_id(client, flags.stop)
            named = (
                None if flags.session is None else _session_id(client, flags.session)
            )
        except ClientError as error:
            sys.stderr.write(f"Error: {error}\n")
            return 1
        if stop is not None:
            return _stopped(client, stop)
        # Built here before a new session opens, so a setting it refuses leaves none
        # behind; on another host, only sagent's parser checked them here.
        if named is None and flags.on is None:
            unbuilt = _unbuilt(args, client=client)
            if unbuilt:
                sys.stderr.write(f"Error: {unbuilt}\n")
                return 1
        # The server's own agents are remote agents, which take only some flags: checked
        # here too, by the rule the server keeps, so a start they refuse opens no session.
        if named is None and flags.on == "":
            refused = remote_flags_refused(start_args(flags.time_limit, args))
            if refused:
                sys.stderr.write(f"Error: {refused}\n")
                return 1
        try:
            # Asked before a session opens, so a name already taken leaves none behind.
            if flags.name is not None and _name_taken(
                client,
                name=flags.name,
                session=named,
            ):
                sys.stderr.write(f"Error: a tab of yours is named {flags.name!r}\n")
                return 1
            session_id = (
                named
                or client.session_start(
                    SessionStart(cli="sagent", cli_session_id=chat_session_id(uuid4())),
                ).id
            )
        except ClientError as error:
            sys.stderr.write(f"Error: {error}\n")
            return 1
        if flags.on is not None:
            return _placed_on(
                client,
                flags,
                args,
                session_id=session_id,
                host=flags.on,
                cwd="~" if flags.cwd is None else flags.cwd,
                checkout=None,
            )
        cwd = Path.cwd() if flags.cwd is None else Path(flags.cwd).expanduser()
        # Only a screen runs in this process. An agent with none would end with
        # whatever ran this command (a tool call's time limit, a closed ssh, a cron
        # line), so this computer's daemon serves it, as ``--on`` this host does.
        if not sys.stdin.isatty() or flags.headless:
            return _placed_on(
                client,
                flags,
                args,
                session_id=session_id,
                host=host_name(profile.url),
                cwd=str(cwd),
                checkout=cwd,
            )
        placement = place_run(
            client,
            session_id=session_id,
            environ=os.environ,
            cwd=cwd,
            name=flags.name or "",
        )
        if flags.name is not None and placement is None:
            sys.stderr.write(f"Error: the chat could not be named {flags.name!r}\n")
            return 1
        # Told to this process's environment, which each tool the agent runs inherits.
        os.environ.update(placement_env(placement))
        try:
            key = from_plain(
                client.post(
                    SESSION_PROCESS_PATH.format(session_id=session_id),
                    retry_attempts=1,
                ),
                _ForegroundKey,
            )
        except (ClientError, ReadError) as error:
            sys.stderr.write(f"Error: {error}\n")
            return 1
        os.environ["TRACKINIZER_URL"] = client.base_url
        os.environ["TRACKINIZER_TOKEN"] = key["token"]
        return _signalled(
            args,
            session_id=session_id,
            process_id=key["process_id"],
            client=client,
            tui=True,
            host=host_name(profile.url),
            time_limit=flags.time_limit,
            remote=False,
            records_key=key["token"],
        )


class ServeClient(
    PartReader,
    PartUploader,
    HostLister,
    SocketClient,
    AgentMessenger,
    CanvasClient,
    KnowOpClient,
    Protocol,
):
    """The ``Client`` an agent process holds: the calls it makes, its server and key."""


async def serve(
    args: Sequence[str],
    *,
    session_id: UUID,
    process_id: UUID,
    client: ServeClient,
    tui: bool,
    host: str,
    time_limit: timedelta | None = None,
    remote: bool = False,
    records_key: str = "",
) -> int:
    """Run the session's agent here, live, until it ends; return the exit code.

    Args:
      args: sagent's flags, none of which picks a journal.
      session_id: The session to serve.
      process_id: This process's id, which its ``Hello`` names.
      client: Talks to the server, with the key this process serves the session with.
      tui: Whether sagent's screen runs, for a person at this terminal.
      host: The host this runs on, as the server enrolled it.
      time_limit: How long after it starts it ends itself, as a stop ends it; ``None``
        for no limit.
      remote: Whether the server placed it for a remote agent, which starts and links
        no sagent daemon of its own and runs only the slash lines
        :data:`~knowop.process.remote_commands.REMOTE_AGENT` lists; else
        it is on a person's own host, with its daemon and every slash line. Either
        resumes a model its allowed providers lack on the same-vendor counterpart
        they offer, else ``openai/sol-6.2`` (or the first offered provider's
        ``default`` when ``openai`` is not offered).
      records_key: The foreground process's separate key for record tools.

    Returns:
      code: The exit code, as the module's docstring lists them.

    """
    hello = Hello(process_id=process_id, version=knowop_version(), host=host)
    try:
        # Read here, before the server hears of it: a flag naming no provider fails as
        # soon as it is read.
        offered = _offered(args)
        # Said before the restore: a long session's, with its agents', may take
        # minutes, and the server gives up on a start that has said nothing. It counts
        # the agent up once it says what it does, so a start that cannot restore or
        # build it is still undone.
        async with SessionSocket(
            client,
            session_id=session_id,
            hello=hello,
            give_up_sec=None if tui else _GIVE_UP_SEC,
        ) as socket:
            sys.stdout.write(f"{session_id}\n")
            sys.stdout.flush()
            live = asyncio.Event()
            ended = await first_done(
                _restored_live(
                    args,
                    offered=offered,
                    socket=socket,
                    session_id=session_id,
                    client=client,
                    tui=tui,
                    host=host,
                    time_limit=time_limit,
                    remote=remote,
                    records_key=records_key,
                    live=live,
                ),
                _closed_starting(socket, live=live),
            )
    except SocketClosedError as closed:
        sys.stderr.write(f"Error: {closed.reason}\n")
        return _EXITS[closed.code]
    except JournalInUseError as error:
        sys.stderr.write(f"Error: {error}\n")
        return 3
    except (
        StartError,
        ClientError,
        NotResumableError,
        LossyConversionError,
        UnknownProviderError,
    ) as error:
        sys.stderr.write(f"Error: {error}\n")
        return 1
    if ended.reason:
        sys.stderr.write(f"{ended.reason}\n")
    return ended.code


@contextlib.asynccontextmanager
async def delivering(
    inputs: AsyncIterator[Input],
    *,
    agent: Agent,
    team: Team,
    relay: ServerRelay,
    commands: Awaitable[Commands],
    publisher: Publisher,
    canvas: CanvasTools,
    app: AppTools,
    receipts: Receipts,
    allowed: Allowed | None = None,
) -> AsyncGenerator[asyncio.Future[Ended]]:
    """Deliver each input to the agent, as its kind says, while the block runs.

    A halt halts the turn at once; one for ``all`` halts every agent of the team. An
    agent's message from another session goes to the team at once, booked as its
    sender booked it. A person's line is received in ``receipts`` as it arrives, then
    pushed as a message from its author to the agent it names, and a slash line runs
    in ``commands``, each in its turn after the slash line before it; a ``/spawn``
    line (:data:`SPAWN`) spawns its agent from the root, with no turn of the root's
    model, while the lines after it run on. A line that names the canvas it was sent
    from moves the canvas tools to it as it arrives, and the action tokens it hands
    for app threads go to the app tools.

    Args:
      inputs: The inputs, as they come down the socket.
      agent: The root agent.
      team: The session's agents, one of whom a line may name.
      relay: Takes an agent's message from another session.
      commands: The root agent's commands, which run each slash line and say what
        it did; awaited at the first slash line.
      publisher: Says what does not read, and sends the settings a slash line changed.
      canvas: The session's canvas tools, which act on the canvas Chat named last.
      app: The session's app tools, which search with each thread's latest token.
      receipts: Journals each line as received, and how it ends; a line still
        waiting as the block ends stays open there, for its caller to settle.
      allowed: The only slash lines a remote agent runs, ``/spawn`` too; ``None`` on
        a person's own host, which runs every one.

    Yields:
      quit_ran: Resolves once a ``/quit`` ran.

    """
    quit_ran = asyncio.Future[Ended](loop=asyncio.get_running_loop())
    lines: asyncio.Queue[AgentMessage | Command] = asyncio.Queue()
    spawning: set[asyncio.Task[None]] = set()
    tasks = [
        asyncio.create_task(
            _delivered(
                inputs,
                agent=agent,
                team=team,
                relay=relay,
                publisher=publisher,
                lines=lines,
                canvas=canvas,
                app=app,
                receipts=receipts,
            ),
        ),
        asyncio.create_task(
            _ran(
                lines,
                agent=agent,
                team=team,
                commands=commands,
                publisher=publisher,
                quit_ran=quit_ran,
                spawning=spawning,
                receipts=receipts,
                allowed=allowed,
            ),
        ),
    ]
    try:
        yield quit_ran
    finally:
        # Waited for: a slash line still running has ended before its caller closes
        # what it uses. A spawn's agent stops its first turn and stays.
        ending = [*tasks, *spawning]
        for task in ending:
            _ = task.cancel()
        _ = await asyncio.gather(*ending, return_exceptions=True)


async def first_done[T](*awaited: Awaitable[T]) -> T:
    """Return what the first of ``awaited`` to finish returns; cancel the rest.

    Args:
      *awaited: What to wait on; of two that finish at once, the first named wins.

    Returns:
      result: What it returned.

    """
    tasks = [asyncio.ensure_future(each) for each in awaited]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            _ = task.cancel()
        _ = await asyncio.gather(*tasks, return_exceptions=True)
    return next(task for task in tasks if task in done).result()


def agent_tools(
    canvas: CanvasTools,
    knowop: KnowOpTools,
    *,
    app: AppTools,
    apps: bool,
) -> list[Tool]:
    """Bind the Canvas, KnowOp, AppSend and AppRead tools to this process's session.

    Every agent of the process gets Canvas and KnowOp, on a person's host and as a
    remote agent, and AppSend and AppRead with ``apps``; sagent's ``--tools``
    chooses each as one of its own. Canvas's arguments are the shape of
    :meth:`CanvasTools.act`, ``set``'s settings the schema ``canvas`` holds,
    which is also all it sends; its description is ``CANVAS_DESCRIPTION``, and a
    picture it answers with reaches the model as an attachment. KnowOp's
    ``trax.read`` and ``trax.write`` actions read and change records, under the
    process's key. AppSend and AppRead post in and read a thread of an external app
    through the ``chat-thread`` on ``PATH``; one thread's calls run in order.

    Args:
      canvas: The session's canvas tools.
      knowop: The session's server tools.
      app: What AppSend and AppRead run on, holding each thread's action token.
      apps: Whether AppSend and AppRead are given too.

    Returns:
      tools: The ``Canvas`` and ``KnowOp`` tools, then ``AppSend`` and ``AppRead``
        with ``apps``.

    """
    made = tool(
        _answering(canvas.act),
        name=CANVAS_TOOL,
        description=CANVAS_DESCRIPTION,
    )
    made.schema = with_settings(made.schema, canvas.settings)
    return [
        made,
        tool(knowop.act, name=KNOWOP_TOOL, description=KNOWOP_DESCRIPTION),
        *([AppSend(app=app), AppRead(app=app)] if apps else []),
    ]


# Handed to the tool, where trax reads the same key from the profile: in the
# environment, every command the agent runs would inherit it. A server a person
# named (``--tool.Recall.url``) stands, and is sent no key of this process's.
def recall_here(team: Team, *, url: str, key: str, session_id: UUID) -> None:
    """Set each agent's ``Recall`` to search this process's server near its session.

    Args:
      team: The session's agents; one spawned later copies its spawner's tools.
      url: The server this process reports to.
      key: The key it serves the session with, which ``Recall`` sends to ``url`` alone.
      session_id: The session, as the server stores it.

    """
    for member in team.values():
        tools = member.runtime.tools
        recall = tools.get(Recall.name)
        if isinstance(recall, Recall) and not recall.url:
            tools[Recall.name] = replace(
                recall,
                url=url,
                key=key,
                session=str(session_id),
            )


class SessionRow(TypedDict):
    """A session's own row, as ``/api/web/get`` answers it: whose, and its CLI's id.

    A chat's CLI id names its conversation, ``chat:<conversation id>``
    (``chat_conversation_id``).
    """

    account: str
    cli_session_id: str | None


# Read once, for whose session it is and for its chat: a session that is no chat
# reads nothing more.
def session_row(client: ServeClient, session_id: UUID) -> SessionRow | None:
    """Return the session's own row, as ``/api/web/get`` answers it.

    Args:
      client: Talks to the server, with the key this process serves the session with.
      session_id: The session.

    Returns:
      row: Whose session it is and its CLI's id; ``None`` when the server does not
        say, warned.

    """
    try:
        return from_plain(client.get(f"/api/web/get/{session_id}"), _Fetched)["self"]
    except (ClientError, ReadError) as error:
        logger.warning(
            "could not read the session's own row: %s",  # pragma: no mutate[diagnostic-text] -- Only an operator reads this warning.
            error,
        )
        return None


# The server says who, for the key it is asked with: no one types a name, and none
# is read from this computer. At a screen the lines typed are the key's person's;
# with none, every line comes from Chat, and the session is whoever it is held for.
def session_user(
    client: ServeClient,
    row: SessionRow | None,
    *,
    tui: bool,
) -> str | None:
    """Return whose session the agent is told it is.

    Args:
      client: Talks to the server, with the key this process serves the session with.
      row: The session's own row (:func:`session_row`); ``None`` when unread.
      tui: Whether a person types at this process's screen.

    Returns:
      user: The email of the key's person at a screen, else of the account the
        session is held for; ``None`` when the server does not say.

    """
    if not tui:
        return None if row is None else row["account"]
    try:
        return from_plain(client.get("/api/me/profile"), _Person)["email"]
    except (ClientError, ReadError) as error:
        logger.warning(
            "could not read whose session this is: %s",  # pragma: no mutate[diagnostic-text] -- Only an operator reads this warning.
            error,
        )
        return None


# Only a chat's head says what it is a copy of: the server counts a fork edge only
# when a key of the copy's own person added it (``science_chats._FORK_EDGES``), so no
# one else can name this chat's source; an edge on the session's row alone counts for
# nothing. The source is named by its head, the session that chat now runs on, which
# is where AgentSend reaches its agent.
def fork_line(client: ServeClient, conversation_id: UUID | None) -> str:
    """Return what a copy's agent is told of the chat it was copied from.

    Args:
      client: Talks to the server, with the key this process serves the session with.
      conversation_id: The session's chat; ``None`` for a session that is no chat,
        which reads nothing.

    Returns:
      line: ``assets/fork.md`` naming the source chat's head session; empty for a
        chat that is no copy, and when the server does not say, warned.

    """
    if conversation_id is None:
        return ""
    try:
        head = from_plain(
            client.get(CHAT_PATH.format(conversation_id=conversation_id)),
            _Head,
        )
        if head["forked_from"] is None:
            return ""
        source = from_plain(
            client.get(CHAT_PATH.format(conversation_id=head["forked_from"])),
            _Head,
        )
    except (ClientError, ReadError) as error:
        logger.warning(
            "could not read which chat this one was copied from: %s",  # pragma: no mutate[diagnostic-text] -- Only an operator reads this warning.
            error,
        )
        return ""
    return _FORK.format(seq=source["seq"]).strip()


def answer_interrupted(agent: Agent) -> None:
    """Answer each call the session's last process left with no result ``[interrupted]``.

    A call cut off by a stop, a crash or a move has no result, so Chat draws it
    running. sagent answers such a call only at its next model call, after the
    person's next line, and in a new window Chat does not read. Answered here, at
    the end, it is a plain record Chat pairs with its call at once.

    Args:
      agent: An agent of the session, opened, before its first turn.

    """
    cut_off = pairings(list(agent.session))[1]
    if not cut_off:
        return
    agent.session.append(
        *(
            ToolMessage(
                call_id=cid,
                timestamp=now_timestamp(),
                state="failed",
                stderr=("[interrupted]",),
            )
            for cid in cut_off
        ),
    )
    # Its results now end the history, which the model would answer at the next
    # wake; a resume answers nothing before the person's next line.
    agent.runtime.hold_for_user()
    agent.runtime.publish(types.SessionSaveDue())


async def model_default(
    agent: Agent,
    *,
    models: tuple[str, ...] = KNOWOP_MODELS,
    effort: ThinkingEffort = KNOWOP_EFFORT,
) -> None:
    """Set a new session's agent to the first of ``models`` its provider serves.

    Its provider is the one sagent started it on, so the default never moves a session
    to a provider its host has not signed in to. A provider that serves none of
    ``models`` leaves sagent's, at ``effort`` where that offers it; one that offers no
    such effort keeps its own default, so a start never fails for either. The model
    stands with its settings at once, so the session's next process recalls it, as it
    recalls a person's ``/model``.

    Args:
      agent: The session's root agent, opened, before its first turn.
      models: The model lines, in order; knowop's own default unless something more
        specific says.
      effort: The effort on sagent's model where the provider serves none of ``models``.

    """
    current = agent.model
    for model in models:
        try:
            agent.model = await successor(
                current.provider.__getitem__,
                model,
                current=current,
            )
            break
        except ValueError:
            continue
    else:
        if effort in current.capability.values("thinking_effort"):
            current.settings = current.capability.with_choices(
                current.settings,
                {"thinking_effort": effort},
            )
    # The open stood the model as it was; left to the first turn's save, a process
    # killed before that turn leaves its next process the catalog's.
    agent.runtime.publish(types.SessionSaveDue())


@dataclass(frozen=True, slots=True, kw_only=True)
class Ended:
    """Why an agent process ends."""

    code: int
    """Its exit code."""

    reason: str = ""
    """What it says as it exits; empty for nothing."""

    stopped: bool = False
    """Whether a person stopped or quit it, or its time ran out, so it uploads what it
    has before it ends."""


type _Ending = Literal["answered", "failed", "stopped"]
"""What became of a line from Chat, as its ``message_ended`` record says."""

type _Open = asyncio.Future[Outcome[SessionCompacted] | Outcome[None]] | _Ending | None
"""Where an open line stands: received, submitted (its runtime's future), or ended
with an end the journal has not yet taken."""


@dataclass(slots=True, kw_only=True)
class Receipts:
    """Each line from Chat this process received, journaled on the root as it ends.

    Nothing existing keeps this: a runtime's futures are its own and die with it, a
    line waiting behind a slash line is in no runtime yet, and the publisher only
    uploads. The root's journal, open for the whole process, keeps each line's start
    and end, and a resume reads them back from it.

    ``message_received`` is written, and flushed, as the line arrives, before it
    waits for any agent: received by this process, not yet taken by one (the
    ``AgentMessage``'s ``extra["input"]`` says that). A line the server accepted
    that this process never received is outside it. ``message_ended`` follows once:
    ``answered``, ``failed`` or ``stopped``. An ``answered`` is not ordered against
    a child's journal: the root's record may reach the server before the child's
    reply does.

    A journal that refuses a record resolves :attr:`broken`, and the process ends:
    it no longer keeps what it receives. An end it refused stays open, to be written
    as it ended when the process settles.
    """

    root: Agent
    open: dict[str, _Open] = field(default_factory=dict[str, _Open])
    """Each line received and not ended, by its input, and where it stands."""

    broken: asyncio.Future[Ended] = field(default_factory=asyncio.Future[Ended])
    """Resolved, saying why, once the journal refuses a record."""

    known: set[str] = field(default_factory=set[str])
    """Each input already handed down to this session, by its id, so none runs twice."""

    def receive(self, sent: str) -> None:
        """Journal the input ``sent`` as received; it is open until it ends."""
        self.open[sent] = None
        _ = self._journal(_record("message_received", {"input": sent}))

    def submit(self, message: AgentMessage, *, to: Agent) -> None:
        """Send the received ``message`` to ``to``; it ends as that runtime ends it."""
        sent = _input(message)
        ended = to.runtime.submit(message)
        self.open[sent] = ended
        ended.add_done_callback(partial(_ended_by, self, sent))

    def end(self, sent: str, ending: _Ending) -> None:
        """Journal the open input ``sent`` as ended so; one ended already stays."""
        if sent not in self.open:
            return
        self.open[sent] = ending
        if self._journal(_record("message_ended", {"input": sent, "outcome": ending})):
            del self.open[sent]

    # Each runtime is quit first, as closing it would later: one still at work could
    # otherwise answer a line already ended ``stopped``. The lines are taken out
    # first, so a callback that comes meanwhile writes nothing; the one write is in
    # ``finally``, so a cancel or a spent deadline cannot skip it, and it has no await
    # a second cancel could cut.
    async def settle(self, *, quiesce: Iterable[Agent], by: float) -> None:
        """Quit each agent of ``quiesce``; then end every open line, in one write.

        Args:
          quiesce: The agents whose runtimes may hold an open line.
          by: When, on the running loop's clock, to stop waiting for those runtimes;
            a line one has not ended by then ends ``stopped``.

        """
        settling, self.open = self.open, dict[str, _Open]()
        for agent in quiesce:
            agent.runtime.push(types.SessionQuit())
        waited = [e for e in settling.values() if isinstance(e, asyncio.Future)]
        try:
            if waited:
                loop = asyncio.get_running_loop()
                _ = await asyncio.wait(waited, timeout=max(by - loop.time(), 0))
        finally:
            _ = self._journal(*_ends(settling))

    def end_left_open(self) -> None:
        """End every open line as it stands, in one write: no runtime holds any yet."""
        settling, self.open = self.open, dict[str, _Open]()
        _ = self._journal(*_ends(settling))

    # The save writes what the runtime added first, as sagent's own turn-stop note
    # waits for it, and asks for the upload, which reads the journal once its task
    # runs: the records are in it by then.
    def _journal(self, *records: UncategorizedRecord) -> bool:
        """Append ``records`` to the root's journal in one flushed write; return whether it took them."""
        self.root.runtime.publish(types.SessionSaveDue())
        journal = self.root.session.journal
        try:
            journal.append(*records)
            journal.flush()
        except OSError as error:
            if not self.broken.done():
                self.broken.set_result(
                    Ended(
                        code=1,
                        reason=f"Error: the session's journal cannot be written: {error}",
                    ),
                )
            return False
        return True


# A process that could not read the schema still starts. Its set then names no
# setting, and changes none: under a person's own key the server would take settings
# an agent's tool may not change.
async def _agent_settings(client: ServeClient) -> Mapping[str, PlainTree]:
    """Return the schema of a change of settings the server takes from an agent."""
    try:
        return await asyncio.to_thread(agent_settings, client)
    except (ClientError, ReadError) as error:
        logger.warning("could not read the settings an agent may change: %s", error)
        return {"type": "object"}


# The wrapper keeps the tool's own signature and docstring (``wraps``), which sagent
# reads for its schema and each argument's description.
def _answering(
    function: Callable[..., Awaitable[str | Picture]],
) -> Callable[..., Awaitable[str | _Answer]]:
    """Return ``function``, answering as a sagent tool does: a picture as an attachment."""

    @wraps(function)
    async def answering(**arguments: object) -> str | _Answer:
        return _answer(await function(**arguments))

    return answering


type _Answer = ToolOutput[UncategorizedToolResult, Attachment | str, str]
"""A tool's answer that carries a picture."""


def _answer(said: str | Picture) -> str | _Answer:
    """Return a tool's line as it is, and its picture with its line as an attachment."""
    if isinstance(said, str):
        return said
    return ToolOutput(
        stdout=(said.text, Attachment(mime_descriptor=said.mime, data=said.data)),
        result=UncategorizedToolResult(),
    )


# A process that continues a session is told no canvas again until a tab reloads, so
# the one its restored lines named last stands until a line names another. Every
# window is read for the receipts: a clear or a compaction hides a line from the last.
# A line with no receipt, as one before receipts, is no evidence it went unanswered.
# Run on a worker thread, as the publisher reads the journal: a long one is read from
# its file, once.
def _read_back(
    records: Iterable[SessionRecord],
) -> tuple[UUID | None, list[str], set[str]]:
    """Return the canvas the newest line named, the lines unended, and each received."""
    told: UUID | None = (
        None  # pragma: no mutate[truthiness] -- Its one reader reads only its truth.
    )
    received: dict[str, None] = {}
    known = set[str]()
    for record in records:
        if isinstance(record, AgentMessage):
            told = told_canvas(record) or told
        elif (
            isinstance(record, UncategorizedRecord)
            and record.kind == "message_received"
        ):
            sent = from_plain(record.payload["input"], str)
            received[sent] = (
                None  # pragma: no mutate[truthiness] -- An ordered set: values unread.
            )
            known.add(sent)
        elif isinstance(record, UncategorizedRecord) and record.kind == "message_ended":
            _ = received.pop(from_plain(record.payload["input"], str), None)
    return told, list(received), known


# An agent holds its team's sockets, journals and tools' pipes, and launchd starts every
# macOS process at 256 open files, which a busy session ran out of. Node.js raises its
# own limit as it starts and leaves its children the raised one (src/node.cc, "Raise
# the open file descriptor limit"), as systemd.exec(5) asks: "applications should
# increase their soft limit to the hard limit on their own".
def _raise_open_files_limit() -> None:
    """Raise this process's soft limit on open files to its hard limit; on darwin, its cap."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = hard
    # Darwin refuses a soft limit above ``kern.maxfilesperproc``; its hard limit is
    # commonly unlimited.
    if sys.platform == "darwin":
        cap = _max_files_per_process()
        if cap is not None:
            target = min(hard, cap, key=_count)
    if _count(soft) >= _count(target):
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError) as error:
        logger.warning(
            "open files limit stays at %d: raising it to %d failed: %s",  # pragma: no mutate[diagnostic-text] -- Only an operator reads it; its fields are asserted.
            soft,
            target,
            error,
        )


# ``RLIM_INFINITY`` is -1 on Linux and the largest int on darwin, so it is never
# compared as the number it is.
def _count(limit: int) -> float:
    """Return how many files ``limit`` allows; infinity for ``RLIM_INFINITY``."""
    return math.inf if limit == resource.RLIM_INFINITY else limit


def _max_files_per_process() -> int | None:
    """Return darwin's ``kern.maxfilesperproc``; ``None`` when sysctl cannot read it."""
    value = ctypes.c_uint32()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    status = cast(
        "int",
        ctypes.CDLL(None).sysctlbyname(
            b"kern.maxfilesperproc",
            ctypes.pointer(value),
            ctypes.pointer(size),
            None,
            0,
        ),
    )
    return None if status else value.value


def _served(url: str, args: Sequence[str], *, time_limit: timedelta | None) -> int:
    """Serve the one session a daemon hands on stdin, with the key it hands."""
    try:
        handed = ServeSession.model_validate_json(sys.stdin.readline())
    except ValueError as error:
        sys.stderr.write(f"Error: stdin holds no session to serve: {error}\n")
        return 1
    with Client(url, api_key=handed.token) as client:
        if not handed.remote:
            os.environ["TRACKINIZER_URL"] = client.base_url
            os.environ["TRACKINIZER_TOKEN"] = handed.token
        return _signalled(
            args,
            session_id=handed.session_id,
            process_id=handed.process_id,
            client=client,
            tui=False,
            host=handed.spec.host,
            time_limit=time_limit,
            remote=handed.remote,
        )


def _ran_here(args: Sequence[str]) -> int:
    """Run the action of sagent's ``args`` names here, as sagent's own command."""
    try:
        return subprocess.run(  # noqa: S603 -- this install's sagent, no shell.
            sagent_command(args),
            check=False,
        ).returncode
    # The action had the terminal, and took the Ctrl+C as its own.
    except KeyboardInterrupt:
        return 130


# The build ``serve`` makes, less a journal and sagent's daemon, closed at once: what it
# refuses, a setting no agent has or a provider not signed in, the run would refuse
# only after its session had opened.
def _unbuilt(args: Sequence[str], *, client: Client) -> str:
    """Return why sagent cannot build the agent ``args`` describe; empty when it can."""
    try:
        asyncio.run(_built(args, client=client))
    except StartError as error:
        return str(error)
    return ""


async def _built(args: Sequence[str], *, client: Client) -> None:
    """Build and close the agent ``args`` describe, with the tools a run gives it."""
    flags, given = parse_flags([*args, "--ephemeral"])
    canvas = CanvasTools(client, canvas_id=None, settings={"type": "object"})
    async with opened(
        flags,
        given=given,
        interactive=False,
        user=None,
        use_daemon=False,
        tools=agent_tools(
            canvas,
            KnowOpTools(
                client,
                session_id=None,
                records=Records(client.base_url, api_key=client.api_key),
            ),
            app=AppTools(),
            # Named, so ``--tools`` may name them; no run offers them unasked.
            apps=flags.tools is not None,
        ),
    ):
        pass


def _signalled(
    args: Sequence[str],
    *,
    session_id: UUID,
    process_id: UUID,
    client: ServeClient,
    tui: bool,
    host: str,
    time_limit: timedelta | None,
    remote: bool,
    records_key: str = "",
) -> int:
    """Run :func:`serve`, answering Ctrl+C and SIGTERM as sagent does."""
    try:
        return asyncio.run(
            _within_signals(
                serve(
                    args,
                    session_id=session_id,
                    process_id=process_id,
                    client=client,
                    tui=tui,
                    host=host,
                    time_limit=time_limit,
                    remote=remote,
                    records_key=records_key,
                ),
            ),
        )
    # ``signals`` answers the first one by cancelling the run, which ``asyncio.run``
    # raises again as ``CancelledError``.
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130


async def _within_signals(served: Awaitable[int]) -> int:
    """Await ``served`` with the first SIGINT or SIGTERM cancelling it."""
    with signals():
        return await served


async def _restored_live(
    args: Sequence[str],
    *,
    offered: Sequence[str],
    socket: SessionSocket,
    session_id: UUID,
    client: ServeClient,
    tui: bool,
    host: str,
    time_limit: timedelta | None,
    remote: bool,
    records_key: str,
    live: asyncio.Event,
) -> Ended:
    """Restore the session's journal, build its agent, and run it live until it ends."""
    choice = await asyncio.to_thread(_journal, client, session_id, offered=offered)
    # The skill folders a remote agent's service names, merged into its user's, which
    # sagent loads.
    named = os.environ.get(SKILL_DIRS)
    if named is not None:
        _ = merged(
            (Path(each) for each in named.split(os.pathsep) if each),
            into=data_dir() / "rekursiv-ai" / "sagent" / "skills",
        )
    row = await asyncio.to_thread(session_row, client, session_id)
    # Every start, as sagent builds the system prompt at each: a line in the
    # conversation could be compacted away.
    told = await asyncio.to_thread(
        fork_line,
        client,
        chat_conversation_id(None if row is None else row["cli_session_id"]),
    )
    flags, given = parse_flags(
        [*(appended(args, told) if told else args), "--session", str(choice.path)],
    )
    # A setting sagent is given applies over the one a session stood on, so the
    # default is set for a session with no records yet alone: given at each start,
    # it would undo a person's ``/model`` at every restart. A flag naming the model
    # or the effort is the person's own choice, and wins.
    fresh = not (choice.start or choice.restored or choice.path.exists()) and not any(
        name == "model" or name.endswith("effort") for name, _ in given
    )
    # Each tool the agent runs here inherits it: ``knowop watch-pr`` and ``knowop
    # session`` read the session from it. A host's daemon strips every ``TRAX_*`` from
    # the tools it runs for another host's agent, which asks ``session.self`` instead.
    os.environ["TRAX_SESSION"] = str(session_id)
    canvas = CanvasTools(
        client,
        canvas_id=canvas_from_env(os.environ),
        settings=await _agent_settings(client),
    )
    user = await asyncio.to_thread(session_user, client, row, tui=tui)
    # A chat app's bot is a service account whose host's login names it, beside the
    # app's credential: the account is the server's to attest, and a caller's start
    # names none. At a screen ``user`` is the key's person, so it fails closed there,
    # as it does with the row unread or the name unset or empty. The server matches
    # an account in any case.
    bot = os.environ.get("KNOWOP_APP_TOOLS_ACCOUNT", "").strip().lower()
    apps = flags.tools is not None or (
        not tui and bool(bot) and user is not None and user.lower() == bot
    )
    app = AppTools()
    async with opened(
        flags,
        given=given,
        interactive=tui,
        user=user,
        use_daemon=not remote,
        tools=agent_tools(
            canvas,
            KnowOpTools(
                client,
                session_id=session_id,
                records=Records(client.base_url, api_key=records_key or client.api_key),
            ),
            app=app,
            apps=apps,
        ),
    ) as o:
        if fresh:
            await model_default(o.agent)
        live.set()
        return await _live(
            o,
            socket=socket,
            client=client,
            session_id=session_id,
            choice=choice,
            host=host,
            tui=tui,
            history=flags.history,
            time_limit=time_limit,
            allowed=REMOTE_AGENT if remote else None,
            remote=remote,
            canvas=canvas,
            app=app,
        )


def _journal(
    client: ServeClient,
    session_id: UUID,
    *,
    offered: Sequence[str],
) -> JournalChoice:
    """Return the journal this process writes the session in."""
    return session_journal(
        session_id,
        client.read_session_parts(session_id),
        client=client,
        lossy=True,
        offered=offered,
        keyed=_paired(offered),
        fallback=_fallback(offered),
    )


# A subscription's provider class extends its vendor's keyed one (``AnthropicSub`` is
# an ``Anthropic``), so either serves the same models under the same names. Read here,
# in the agent process: the rest of the shipped client has no sagent runtime to read.
def _paired(offered: Collection[str]) -> tuple[tuple[str, str], ...]:
    """Return each provider ``offered`` lacks, paired with its first offered counterpart."""
    listed = listings()
    pairs: list[tuple[str, str]] = []
    for each in listed:
        assert isinstance(each, type)
        if each.section in offered:
            continue
        for other in listed:
            assert isinstance(other, type)
            if other.section in offered and (
                issubclass(each, other) or issubclass(other, each)
            ):
                pairs.append((each.section, other.section))
                break
    return tuple(pairs)


def _fallback(offered: Sequence[str]) -> str:
    """Return the fallback ``PROVIDER/MODEL`` when ``offered`` lacks a provider and its counterpart."""
    if not offered or "openai" in offered:
        return "openai/sol-6.2"
    return f"{offered[0]}/default"


# Sagent joins ``$SAGENT_PROVIDER`` to ``--allow-providers`` (its flag's help says so).
def _offered(args: Sequence[str]) -> tuple[str, ...]:
    """Return the providers sagent's ``args`` let it use, by their own names; empty for all."""
    flags, _ = parse_flags(args)
    named = [each.strip() for each in flags.allow_providers.split(",") if each.strip()]
    joined = os.environ.get("SAGENT_PROVIDER", "")
    if not named:
        return ()
    return tuple(ModelCatalog().allow([*named, *([joined] if joined else [])]))


async def _live(
    o: OpenAgent,
    *,
    socket: SessionSocket,
    client: ServeClient,
    session_id: UUID,
    choice: JournalChoice,
    host: str,
    tui: bool,
    history: Path | None,
    time_limit: timedelta | None,
    allowed: Allowed | None,
    remote: bool,
    canvas: CanvasTools,
    app: AppTools,
) -> Ended:
    """Run the open agent live until a stop, its time limit, a quit, or an answer that ends it."""
    publisher = Publisher(
        o.agent,
        team=o.team,
        client=client,
        session_id=session_id,
        part=choice.part,
        start=choice.start,
        send=socket.send,
        agents=choice.agents,
        lost=choice.lost,
    )
    o.agent.runtime.observers.append(publisher)
    if choice.lost:
        publisher.to_user("KnowOp", _lost_notice(choice.lost))
    # A message to the person, not a note: Chat bands it amber, where a note is grey.
    if choice.unoffered:
        publisher.to_user(
            "KnowOp",
            _switched_notice(
                choice.unoffered,
                to=o.agent.model.provider.name,
                model=cache_key(o.agent.model),
                host=host,
                remote=remote,
            ),
        )
    if choice.switched:
        publisher.to_user(
            "KnowOp",
            _agents_switched_notice(choice.switched, host=host, remote=remote),
        )
    # After the publisher listens: the save each answer asks for uploads it at once,
    # where before it would wait for the person's next turn.
    for member in o.team.values():
        answer_interrupted(member)
    # The agent runs from ``opened`` on, so nothing is awaited before the publisher
    # listens: what the agent says meanwhile, its first idle among it, would reach no
    # viewer. The journal is read then, off the loop, and before any line is delivered.
    told, unended, known = await asyncio.to_thread(
        _read_back,
        o.agent.session.history(),
    )
    canvas.canvas_id = told or canvas.canvas_id
    # The process that received these died before it ended them. The save that writes
    # their ends also asks for the upload of any end it journaled and never uploaded,
    # which would else wait for the next line. Nothing runs them: nothing is waited.
    receipts = Receipts(root=o.agent, open=dict.fromkeys(unended), known=known)
    receipts.end_left_open()
    # Chat is the user an agent's send to ``user`` reaches. At a terminal the screen
    # takes it over as it builds (``Views``), and prints it there.
    o.team.to_user = publisher.to_user
    recall_here(o.team, url=client.base_url, key=client.api_key, session_id=session_id)
    commands = asyncio.Future[Commands]()
    build = _telling(
        partial(Commands, allowed=allowed),
        root=o.agent,
        publisher=publisher,
        built=commands,
    )
    if not tui:
        # No screen builds them, or prints what they say.
        _ = build(
            o.agent,
            catalog=o.catalog,
            team=o.team,
            print_output=_dropped_output,
            screen=o.screen,
            panes=Panes(),
            theme=o.theme,
        )
    # The agents here reach another session's, on any host, through the server.
    relay = ServerRelay(
        client,
        session_id=session_id,
        team=o.team,
        root=o.agent.runtime.tool_context.label,
    )
    o.team.relay = relay
    loop = asyncio.get_running_loop()
    # When the stop's halt, settling and last upload give up, once it is known.
    stop_by = math.inf
    try:
        async with (
            HostFollower(
                HostFollower.Config(),
                client=client,
                url=client.base_url,
                api_key=client.api_key,
                remote=o.remote,
                keep=o.links,
            ) as hosts,
            relay,
        ):
            try:
                async with delivering(
                    socket.inputs(),
                    agent=o.agent,
                    team=o.team,
                    relay=relay,
                    commands=commands,
                    publisher=publisher,
                    canvas=canvas,
                    app=app,
                    receipts=receipts,
                    allowed=allowed,
                ) as quit_ran:
                    for member in {o.agent, *o.team.values()}:
                        tool_ = member.tools.get("RemoteTool")
                        if isinstance(tool_, RemoteTool):
                            member.runtime.tools[tool_.name] = hosts.tool(tool_)
                    screen = (
                        [
                            _quit_at_screen(
                                run(
                                    o.agent,
                                    catalog=o.catalog,
                                    team=o.team,
                                    history=history,
                                    show_thinking=o.screen.show_thinking,
                                    theme=o.theme,
                                    commands=build,
                                ),
                            ),
                        ]
                        if tui
                        else []
                    )
                    ended = await first_done(
                        _closed(socket),
                        quit_ran,
                        _upload_ended(publisher),
                        receipts.broken,
                        *screen,
                        *([] if time_limit is None else [_timed_out(time_limit)]),
                    )
                    stop_by = loop.time() + _STOPPED_SEC
                    if ended.stopped:
                        with contextlib.suppress(TimeoutError):
                            async with asyncio.timeout_at(stop_by):
                                await _halted(o.agent)
            finally:
                # No line is received from here on, after an end or a cancel (a
                # SIGTERM). Each still open ends now, while the root's journal is
                # open (a child closes after it) and before the last upload.
                await receipts.settle(
                    quiesce={o.agent, *o.team.values()},
                    by=min(stop_by, loop.time() + _STOPPED_SEC),
                )
            if ended.stopped:
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout_at(stop_by):
                        await publisher.caught_up()
                # The stop decided the exit, which says nothing of a refused upload.
                if publisher.ended.done():
                    logger.warning(
                        "did not store the last records: %s",
                        publisher.reason,
                    )
            return ended
    finally:
        await publisher.aclose()
        # Closed twice at a terminal, by the screen first, which a close allows.
        if commands.done():
            await commands.result().aclose()


def _switched_notice(was: str, *, to: str, model: str, host: str, remote: bool) -> str:
    """Return the Chat notice when a restored session moves off ``was``."""
    if remote:
        return (
            f"Your provider {was} was switched to {to} because KnowOp's cloud cannot"
            f" sign in to {was}. This chat now runs on {model}, billed to this chat's"
            f" owner. To switch back, resume it on a host signed in to {was}."
        )
    return (
        f"Your provider {was} was switched to {to} because {host} does not offer"
        f" {was}. This chat now runs on {model}."
    )


def _lost_notice(lost: Sequence[str]) -> str:
    """Return the Chat notice when a restore could not bring back the agents ``lost``."""
    if len(lost) == 1:
        return f"Couldn't resume {lost[0]} here. Its tab is read-only."
    return f"Couldn't resume {', '.join(lost)} here. Their tabs are read-only."


def _agents_switched_notice(switched: Sequence[str], *, host: str, remote: bool) -> str:
    """Return the Chat notice when a restore moved the models of the agents ``switched``."""
    why = "KnowOp's cloud cannot sign in to" if remote else f"{host} does not offer"
    return (
        f"These agents switched provider because {why} theirs: {', '.join(switched)}."
    )


# One ``Commands`` for the root agent, whoever sends the line: a slash line from Chat
# prints at the terminal and changes the screen that draws, and one typed at the
# terminal is told to Chat. The screen builds it, with its own printer and panes,
# once: its view of the root agent lasts as long as the screen (``Views``).
def _telling[**P](
    build: Callable[P, Commands],
    *,
    root: Agent,
    publisher: Publisher,
    built: asyncio.Future[Commands],
) -> Callable[P, Commands]:
    """Return ``build`` whose commands for ``root`` also tell Chat what they say."""

    def telling(*args: P.args, **kwargs: P.kwargs) -> Commands:
        commands = build(*args, **kwargs)
        if commands.agent is root:
            print_output = commands.print_output

            def both(output: CommandOutput) -> None:
                print_output(output)
                publisher.print_output(output)

            commands.print_output = both
            publisher.commands = commands
            built.set_result(commands)
        return commands

    return telling


def _dropped_output(output: CommandOutput) -> None:
    """Print nowhere what a command said: headless, Chat alone is told."""
    del output


async def _closed(socket: SessionSocket) -> Ended:
    """Return why the process ends, once the socket closes for good."""
    # Shielded: two wait on it, and one that stops waiting would cancel the other's.
    code = await asyncio.shield(socket.closed)
    return Ended(code=_EXITS[code], reason=socket.reason, stopped=code == CLOSE_ENDED)


# Stopped as it restores, a process has said nothing worth storing, and one started in
# its place may serve the session already: gone on with, it would open a part newer
# than that one's and end it. A live one halts and uploads first (``_live``).
async def _closed_starting(socket: SessionSocket, *, live: asyncio.Event) -> Ended:
    """Return why the process ends, if the socket closes for good before it is live."""
    ended = await _closed(socket)
    if live.is_set():
        await asyncio.get_running_loop().create_future()
    return ended


async def _timed_out(time_limit: timedelta) -> Ended:
    """Return why the process ends, once its time limit is up: as a stop ends it."""
    loop = asyncio.get_running_loop()
    up = loop.create_future()
    timer = loop.call_later(time_limit.total_seconds(), up.set_result, None)
    try:
        await up
    finally:
        timer.cancel()
    return Ended(
        code=0,
        reason=f"ended at its time limit, {slurm_time(time_limit)}",
        stopped=True,
    )


async def _upload_ended(publisher: Publisher) -> Ended:
    """Return why the process ends, once an upload's answer ends it."""
    # Shielded: another end cancels this wait, which would cancel ``ended`` too, and a
    # refusal of a stop's last upload could then say nothing.
    code = await asyncio.shield(publisher.ended)
    return Ended(code=code, reason=publisher.reason)


async def _quit_at_screen(screen: Awaitable[None]) -> Ended:
    """Return once a person quits sagent's screen."""
    await screen
    return Ended(code=0, stopped=True)


# As sagent's own ``clear`` waits for its event: the halt takes effect at the runtime
# loop's next drain, which publishes it, and what it wrote is journaled by then. Tool
# calls keep running, detached, so waiting for the agent to idle could wait on them.
async def _halted(agent: Agent) -> None:
    """Halt the turn; return once the runtime has taken the halt."""
    taken = asyncio.Event()

    def observe(event: types.RuntimeEvent) -> None:
        if isinstance(event, types.ModelHalt):
            taken.set()

    agent.runtime.observers.append(observe)
    try:
        agent.runtime.halt()
        _ = await taken.wait()
    finally:
        agent.runtime.observers.remove(observe)


# A halt does not wait its turn: a slash line such as ``/login`` runs until a person
# is done with it, and Stop in Chat halts the turn meanwhile, as Ctrl+C at the screen
# does past the line being run there.
async def _delivered(
    inputs: AsyncIterator[Input],
    *,
    agent: Agent,
    team: Team,
    relay: ServerRelay,
    publisher: Publisher,
    lines: asyncio.Queue[AgentMessage | Command],
    canvas: CanvasTools,
    app: AppTools,
    receipts: Receipts,
) -> None:
    """Halt at each halt and hand each agent's message on as it comes; queue the rest."""
    async for sent in inputs:
        # Chat sends a line again under its own id when its first send got no answer,
        # and the server passes every input on, so an id handed down before is dropped
        # here. A line's id outlives this process in its journaled receipt; a halt's, a
        # slash line's and another session's message's are kept only while it runs.
        if str(sent.id) in receipts.known:
            continue
        receipts.known.add(str(sent.id))
        try:
            message = input_message(sent)
        except ValueError as error:
            publisher.print_output(CommandOutput(text=error_text(error), tone="error"))
            receipts.receive(str(sent.id))
            receipts.end(str(sent.id), "failed")
            continue
        app.tokens.update(told_tokens(sent))
        # A root's halt leaves its sub-agents' calls running, each on a runtime of
        # its own; one for ``all``, the server's when the owner can no longer pay or
        # a Stop from an app, halts every agent here and stops every call of each:
        # a halt alone leaves its calls running, detached.
        if isinstance(message, types.ModelHalt) and sent.recipient == "all":
            for halted in team.values():
                halted.runtime.halt(sender=message.sender)
                halted.runtime.push(types.ToolHalt(sender=message.sender))
        elif isinstance(message, types.ModelHalt):
            agent.runtime.halt(sender=message.sender)
        elif isinstance(message, AgentMessage) and sent.booked is not None:
            relay.deliver(message, booked=sent.booked)
        else:
            if isinstance(message, AgentMessage):
                canvas.canvas_id = told_canvas(message) or canvas.canvas_id
                receipts.receive(_input(message))
            lines.put_nowait(message)


async def _ran(
    lines: asyncio.Queue[AgentMessage | Command],
    *,
    agent: Agent,
    team: Team,
    commands: Awaitable[Commands],
    publisher: Publisher,
    quit_ran: asyncio.Future[Ended],
    spawning: set[asyncio.Task[None]],
    receipts: Receipts,
    allowed: Allowed | None,
) -> None:
    """Run each line and slash line in turn; resolve ``quit_ran`` once a ``/quit`` runs."""
    while True:
        message = await lines.get()
        if not isinstance(message, Command):
            named = agent if message.recipient is None else team.get(message.recipient)
            if named is None:
                publisher.print_output(
                    CommandOutput(
                        text=f"No agent {message.recipient!r} here took this line.",
                        tone="error",
                    ),
                )
                receipts.end(_input(message), "failed")
            else:
                receipts.submit(message, to=named)
            continue
        if _SPAWN_LINE.match(message.line):
            _held(
                spawning,
                _spawned(
                    message.line,
                    agent=agent,
                    publisher=publisher,
                    allowed=allowed,
                ),
            )
            continue
        # Shielded: cancelling this must not cancel what the screen has yet to build.
        ran = await asyncio.shield(commands)
        try:
            done = await ran(message.line)
        except Exception as error:
            logger.warning("command %r failed", message.line, exc_info=True)
            ran.print_output(CommandOutput(text=error_text(error), tone="error"))
            continue
        publisher.check_settings()
        if done:
            # As a stop: a remote agent's folder goes as it ends, its journal too.
            quit_ran.set_result(Ended(code=0, stopped=True))
            return


def _ended_by(
    receipts: Receipts,
    sent: str,
    ended: asyncio.Future[Outcome[SessionCompacted] | Outcome[None]],
) -> None:
    """End the input ``sent`` in ``receipts`` as its runtime ended it."""
    receipts.end(sent, _ending(ended.result()))


def _settled(at: _Open) -> _Ending:
    """Return how a line that stands at ``at`` as the process settles ended."""
    if isinstance(at, str):
        return at
    if at is not None and at.done():
        return _ending(at.result())
    return "stopped"


def _ends(settling: Mapping[str, _Open]) -> tuple[UncategorizedRecord, ...]:
    """Return the ``message_ended`` record of each line of ``settling``, as it stands."""
    return tuple(
        _record("message_ended", {"input": sent, "outcome": _settled(at)})
        for sent, at in settling.items()
    )


def _record(kind: str, payload: Mapping[str, PlainTree]) -> UncategorizedRecord:
    """Return a record of a line's receipt or end, stamped now."""
    return UncategorizedRecord(timestamp=now_timestamp(), kind=kind, payload=payload)


def _ending(outcome: Outcome[SessionCompacted] | Outcome[None]) -> _Ending:
    """Return what became of a line its runtime ended as ``outcome``."""
    match outcome:
        case Succeeded():
            return "answered"
        case Failed():
            return "failed"
        case Cancelled():
            return "stopped"


def _input(message: AgentMessage) -> str:
    """Return the id of the input ``message`` came as, as ``input_message`` keeps it."""
    return from_plain(message.extra["input"], str)


def _held(
    running: set[asyncio.Task[None]],
    work: Coroutine[object, object, None],
) -> None:
    """Run ``work`` in a task ``running`` holds while it runs, for a close to cancel."""
    task = asyncio.create_task(work)
    running.add(task)
    task.add_done_callback(running.discard)


# Chat's + sends it, so the person's words reach the new agent as they are and the
# root's model is asked nothing. The spawn runs the agent's first turn, as the root's
# own call would; no call of the root's waits on its reply, which its tab shows.
async def _spawned(
    line: str,
    *,
    agent: Agent,
    publisher: Publisher,
    allowed: Allowed | None,
) -> None:
    """Spawn the agent ``line`` asks for, from the root as its AgentSpawn; say why not."""
    head, _, prompt = line.partition("\n")
    labels = head.split(" ")[1:]
    # The draft that sent it knows its refusal by the label.
    named = f"{SPAWN} {labels[0]}" if labels and labels[0] else SPAWN
    spawn = agent.tools.get(AgentSpawn.name)
    # It runs no sagent command, but a remote agent's lines are its list's alone.
    if allowed is not None and not allowed.allows((SPAWN.removeprefix("/"),)):
        _spawn_refused(publisher, f"{SPAWN} {allowed.refusal}", command=named)
        return
    if len(labels) != 1 or not labels[0] or not prompt.strip():
        _spawn_refused(publisher, _SPAWN_USAGE, command=named)
        return
    if not isinstance(spawn, AgentSpawn):
        _spawn_refused(publisher, "This agent spawns no agents.", command=named)
        return
    arguments: dict[str, PlainTree] = {"label": labels[0], "prompt": prompt}
    try:
        _ = await spawn.call(agent.runtime.tool_context, arguments).result
    except ValueError as error:
        _spawn_refused(publisher, str(error), command=named)
    # Past its checks, as its journal fails to open: else the + draft waits on it.
    except Exception as error:
        logger.warning("spawn of %r failed", labels[0], exc_info=True)
        _spawn_refused(publisher, error_text(error), command=named)


def _spawn_refused(publisher: Publisher, text: str, *, command: str) -> None:
    """Tell why a ``/spawn`` line spawned nothing, as an error of ``command``."""
    publisher.print_output(CommandOutput(text=text, tone="error", command=command))


def _session_id(client: Client, ref: Ref) -> UUID:
    """Return the session a UUID or a number names; a number is looked up."""
    return ref.uuid if isinstance(ref, UuidRef) else client.resolve_id(ref)[1]


def _stopped(client: Client, session_id: UUID) -> int:
    """Stop ``session_id``'s agent, wherever it runs; say where, or why not."""
    try:
        process = client.stop_process(session_id)
    except ClientError as error:
        sys.stderr.write(f"Error: {error}\n")
        return 1
    if process is None:
        sys.stderr.write(f"Error: session {session_id} has had no agent process\n")
        return 1
    sys.stdout.write(f"stopped {session_id} on {process.host}\n")
    return 0


def _name_taken(client: Client, *, name: str, session: UUID | None) -> bool:
    """Say whether a canvas has ``name``, other than the one ``session`` shows."""
    for canvas in client.list_canvases():
        shown = canvas.get("session")
        if canvas.get("name") == name and not (
            isinstance(shown, Mapping) and shown.get("id") == str(session)
        ):
            return True
    return False


# A new session is placed once its agent is up, so a host that refuses it leaves no
# tab, nor a name taken. A session continued is placed first: a move stops the agent
# whose tool runs this command, and the command with it, before the start comes up;
# its chat's tab, which a person may have closed, then shows how the start went. Only
# this computer's daemon starts in a checkout this process can read (``checkout``);
# another host's is there, and this one's would place it by the wrong branch.
def _placed_on(
    client: Client,
    flags: Flags,
    args: Sequence[str],
    *,
    session_id: UUID,
    host: str,
    cwd: str,
    checkout: Path | None,
) -> int:
    """Start the session through ``host``'s daemon and place it; return its code."""
    continued = flags.session is not None
    if continued and _placed_misnamed(
        client,
        flags,
        session_id=session_id,
        checkout=checkout,
    ):
        sys.stderr.write(f"Error: the chat could not be named {flags.name!r}\n")
        return 1
    started = _started_on(
        client,
        flags,
        args,
        session_id=session_id,
        host=host,
        cwd=cwd,
    )
    if started or continued:
        return started
    if _placed_misnamed(client, flags, session_id=session_id, checkout=checkout):
        sys.stderr.write(
            f"Error: its agent runs, but the chat could not be named {flags.name!r}\n",
        )
        return 1
    return 0


def _placed_misnamed(
    client: Client,
    flags: Flags,
    *,
    session_id: UUID,
    checkout: Path | None,
) -> bool:
    """Place the session's chat; return whether the name ``--name`` asked for was not."""
    placement = place_run(
        client,
        session_id=session_id,
        environ=os.environ,
        cwd=checkout,
        name=flags.name or "",
    )
    return flags.name is not None and placement is None


def _started_on(
    client: Client,
    flags: Flags,
    args: Sequence[str],
    *,
    session_id: UUID,
    host: str,
    cwd: str,
) -> int:
    """Start the session through ``host``'s daemon in ``cwd``; return once its agent is up."""
    try:
        _ = started_process(
            client,
            session_id=session_id,
            spec=ProcessSpec(
                host=host,
                login_host=flags.login_host,
                cwd=cwd,
                args=start_args(flags.time_limit, args),
            ),
        )
    except (ClientError, TimeoutError) as error:
        sys.stderr.write(f"Error: {error}\n")
        return 1
    sys.stdout.write(f"{session_id}\n")
    return 0


class _Person(TypedDict):
    """Who a key is, as ``/api/me/profile`` answers."""

    email: str


class _Fetched(TypedDict):
    self: SessionRow


class _Head(TypedDict):
    """What a start reads of a chat's head (``wire_science_chat.ChatHead``)."""

    seq: int
    forked_from: UUID | None


class _ForegroundKey(TypedDict):
    process_id: UUID
    token: str
