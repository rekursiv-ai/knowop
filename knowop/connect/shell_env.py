"""Resolve the environment a person's login shell sets, as VS Code resolves it.

A process launchd or systemd starts at login holds none of what the person's shell
startup files (``~/.zshrc``, ``~/.bash_profile``) set. This is VS Code's
``getResolvedShellEnv`` (``src/vs/platform/shell/node/shellEnv.ts``), ported: the
person's shell, run interactive and as a login shell, runs this interpreter, which
prints its environment between a random marker. That environment is taken whole,
less :data:`RESOLVING`, which is set while it resolves so startup files can tell, and
the runtime folder's variable, which a login shell may set to a session's folder
(https://github.com/microsoft/vscode/issues/22593). The shell has
:data:`TIMEOUT_VARIABLE` seconds, held to 1 to 120, else 10, to answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import asyncio
import math
import os
import pwd
import re
import signal
import sys
import uuid

from trackinizer.lib.posix.child import Child
from trackinizer.lib.userdirs import RUNTIME_DIR_VARIABLE
from treekle import json_loads


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


__all__ = ["RESOLVING", "TIMEOUT_VARIABLE", "Run", "ShellEnvError", "resolved"]

RESOLVING: Final = "KNOWOP_RESOLVING_ENVIRONMENT"
"""Set to ``1`` in the shell while it resolves, as VS Code's own marker is."""

TIMEOUT_VARIABLE: Final = "KNOWOP_SHELL_ENV_TIMEOUT"
"""Seconds the shell has to answer, as VS Code's
``application.shellEnvironmentResolutionTimeout`` setting is."""


class ShellEnvError(Exception):
    """The shell's environment could not be resolved; its text says why."""


class Run(Protocol):
    """Runs the shell; returns its exit code and its output."""

    def __call__(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout_sec: float,
    ) -> tuple[int, bytes]:
        """Run ``argv`` with ``env``; raise ``TimeoutError`` past ``timeout_sec``."""
        ...


# Before ``resolved``, whose default it is.
def _run(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_sec: float,
) -> tuple[int, bytes]:
    """Run the shell, its output read and its errors dropped."""
    return asyncio.run(_shell(argv, env=env, timeout_sec=timeout_sec))


# A session of its own (VS Code's ``detached``) keeps an interactive shell off the
# daemon's terminal. One that outlasts the wait is killed with what its startup files
# started: an interactive shell ignores TERM. One that answers leaves them be.
async def _shell(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_sec: float,
) -> tuple[int, bytes]:
    """Run the shell in a group of its own; stop the group past ``timeout_sec``."""
    child = await Child.start(
        *argv,
        group=True,
        grace_sec=0.0,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    try:
        out, _ = await asyncio.wait_for(child.process.communicate(), timeout_sec)
    except TimeoutError:
        _ = await child.stop()
        raise
    return await child.exited(), out


def resolved(env: Mapping[str, str], *, run: Run = _run) -> dict[str, str]:
    """Return the environment the login shell sets, started from ``env``.

    Args:
      env: The environment the shell starts with, which names it (``SHELL``) and
        the time it has (:data:`TIMEOUT_VARIABLE`).
      run: Runs the shell.

    Returns:
      env: The shell's whole environment, less :data:`RESOLVING` and the runtime
        folder's variable; empty on Windows, and when the shell printed none.

    Raises:
      ShellEnvError: The shell did not answer in time, could not start, failed, or
        printed what is not an environment. Its text names no variable's value.

    """
    if sys.platform == "win32":
        return {}
    mark = uuid.uuid4().hex[:12]
    shell = _system_shell(env)
    try:
        code, out = run(
            [shell, *_shell_args(Path(shell).name, mark)],
            env={**env, RESOLVING: "1"},
            timeout_sec=_timeout_sec(env.get(TIMEOUT_VARIABLE, "")),
        )
    except TimeoutError:
        raise ShellEnvError(
            "Unable to resolve your shell environment in a reasonable time. Please "
            "review your shell configuration and restart.",
        ) from None
    except OSError as error:
        raise ShellEnvError(
            f"Unable to resolve your shell environment: {error}",
        ) from None
    if code:
        raise ShellEnvError(
            "Unable to resolve your shell environment: Unexpected exit code from "
            f"spawned shell ({_exit(code)})",
        )
    found = re.search(f"{mark}({{.*}}){mark}", out.decode(errors="replace"))
    try:
        shell_env = json_loads(found[1] if found else "{}", dict[str, str])
    except ValueError:
        # The text is the person's environment: it is quoted nowhere.
        raise ShellEnvError(
            "Unable to resolve your shell environment: its output is not a JSON "
            "object of strings",
        ) from None
    _ = shell_env.pop(RESOLVING, None)
    _ = shell_env.pop(RUNTIME_DIR_VARIABLE, None)
    return shell_env


def _system_shell(env: Mapping[str, str]) -> str:
    """Return ``SHELL``, else the passwd entry's shell, else ``sh``; never ``/bin/false``."""
    shell = env.get("SHELL") or _passwd_shell() or "sh"
    # Set to bar logins, it would end at once.
    return "/bin/bash" if shell == "/bin/false" else shell


def _passwd_shell() -> str:
    """Return this user's shell as the passwd database names it; empty for none."""
    try:
        return pwd.getpwuid(os.getuid()).pw_shell
    except KeyError:
        return ""


# Each shell's own quoting, as VS Code writes it: older PowerShell drops double quotes
# handed to a program, and nushell runs a quoted word as a command only after ``^``.
def _shell_args(name: str, mark: str) -> list[str]:
    """Return the arguments that run the probe printing the environment in ``name``."""
    probe = (
        f'import json, os; print("{mark}" + json.dumps(dict(os.environ)) + "{mark}")'
    )
    if re.fullmatch(r"(?:pwsh|powershell)(?:-preview)?", name):
        doubled = probe.replace('"', "''")
        return ["-Login", "-Command", f"& '{sys.executable}' -I -c '{doubled}'"]
    if name == "nu":
        return ["-i", "-l", "-c", f"^'{sys.executable}' -I -c '{probe}'"]
    if name == "xonsh":
        return ["-i", "-l", "-c", probe]
    login = ["-ic"] if name in {"tcsh", "csh"} else ["-i", "-l", "-c"]
    return [*login, f"'{sys.executable}' -I -c '{probe}'"]


def _timeout_sec(setting: str) -> float:
    """Return the seconds ``setting`` names, held to 1 to 120; 10 for no number."""
    try:
        seconds = float(setting)
    except ValueError:
        return 10.0
    if math.isnan(seconds):
        return 10.0
    return min(max(seconds, 1.0), 120.0)


def _exit(code: int) -> str:
    """Return a failed shell's exit as Node says it: its code, or its signal."""
    if code < 0:
        return f"code null, signal {signal.Signals(-code).name}"
    return f"code {code}, signal null"
