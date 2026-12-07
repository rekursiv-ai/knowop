"""Resolving the login shell's environment, as VS Code's ``shellEnv.ts`` does."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import asyncio
import os
import pwd
import re
import shlex
import sys

from trackinizer.lib.posix.child import Child
from treekle import json_dumps

import pytest

from knowop.connect.shell_env import ShellEnvError, resolved


if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping, Sequence
    from pathlib import Path


class _Shell:
    """Stands in for the login shell: records how it was run, then answers.

    By default it prints the environment it was handed between the probe's marker.
    """

    def __init__(
        self,
        *,
        code: int = 0,
        out: bytes | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.code = code
        self.out = out
        self.raises = raises
        self.argv: list[str] = []
        self.env: dict[str, str] = {}
        self.timeout_sec = 0.0

    def __call__(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout_sec: float,
    ) -> tuple[int, bytes]:
        self.argv, self.env, self.timeout_sec = list(argv), dict(env), timeout_sec
        if self.raises is not None:
            raise self.raises
        if self.out is not None:
            return self.code, self.out
        mark = _mark(argv[-1])
        return self.code, f"noise\n{mark}{json_dumps(dict(env))}{mark}\n".encode()


def test_a_login_shell_s_environment_is_taken_whole_less_the_marker_and_runtime_dir(
    tmp_path: Path,
) -> None:
    """A real shell sees it is resolving, talks, exports, and runs the probe.

    Not a login ``sh``: one sources the host's ``/etc/profile`` first, 90 ms here.
    The script does what the old test's ``~/.profile`` did; it reads no profile.
    """
    shell = tmp_path / "shell"
    shell.write_text(
        "#!/bin/sh\n"
        "echo noise from the profile\n"
        "export FROM_PROFILE=1\n"
        'export SAW_MARKER="$KNOWOP_RESOLVING_ENVIRONMENT"\n'
        # After -i -l -c, the command the login shell would run.
        'shift 3\nexec /bin/sh -c "$1"\n',
    )
    shell.chmod(0o755)
    env = {
        "HOME": str(tmp_path),
        "PATH": "/usr/bin:/bin",
        "SHELL": str(shell),
        "FROM_DAEMON": "kept",
        "XDG_RUNTIME_DIR": "/run/user/501",
    }

    found = resolved(env)

    assert (found["FROM_PROFILE"], found["SAW_MARKER"]) == ("1", "1")
    assert found["FROM_DAEMON"] == "kept"
    assert "KNOWOP_RESOLVING_ENVIRONMENT" not in found
    assert "XDG_RUNTIME_DIR" not in found


class _Hurried:
    """Stands in for ``asyncio.wait_for``: once the shell says its pid, the wait ends."""

    def __init__(self, said: Path) -> None:
        self.said = said
        self.wait_for = asyncio.wait_for
        self.asked: list[float | None] = []
        self.pid = 0

    async def __call__[T](self, waited: Awaitable[T], seconds: float | None) -> T:
        self.asked.append(seconds)
        self.pid = int(await asyncio.to_thread(self.said.read_text))
        return await self.wait_for(waited, 0)


def test_a_login_shell_that_outlasts_the_wait_is_killed_and_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A real shell that says its pid through a pipe, then holds up the answer.

    Not a login ``sh``: one sources the host's ``/etc/profile`` first, 90 ms here.
    """
    said = tmp_path / "said"
    os.mkfifo(said)
    shell = tmp_path / "slow-shell"
    shell.write_text(f"#!/bin/sh\necho $$ > {said}\nsleep 30\n")
    shell.chmod(0o755)
    hurried = _Hurried(said)
    monkeypatch.setattr(asyncio, "wait_for", hurried)
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "SHELL": str(shell)}

    with pytest.raises(ShellEnvError, match="in a reasonable time"):
        _ = resolved(env)

    assert hurried.asked == [10.0]
    with pytest.raises(ProcessLookupError):
        os.kill(hurried.pid, 0)


@pytest.mark.parametrize(
    ("shell", "args"),
    [
        ("/bin/zsh", ["-i", "-l", "-c"]),
        ("/usr/local/bin/bash", ["-i", "-l", "-c"]),
        ("/bin/tcsh", ["-ic"]),
        ("/bin/csh", ["-ic"]),
    ],
)
def test_the_shell_runs_interactive_and_as_a_login_shell_but_csh_interactive_alone(
    shell: str,
    args: list[str],
) -> None:
    run = _Shell()

    found = resolved({"SHELL": shell, "PATH": "/usr/bin:/bin"}, run=run)

    assert run.argv[:-1] == [shell, *args]
    assert shlex.split(run.argv[-1])[:3] == [sys.executable, "-I", "-c"]
    assert run.env == {
        "SHELL": shell,
        "PATH": "/usr/bin:/bin",
        "KNOWOP_RESOLVING_ENVIRONMENT": "1",
    }
    assert found == {"SHELL": shell, "PATH": "/usr/bin:/bin"}


def _mark(command: str) -> str:
    """Return the marker a probe prints around the environment."""
    found = re.search(r"([0-9a-f]{12})[\"']+ \+ json", command)
    assert found is not None
    return cast(str, found[1])


@pytest.mark.parametrize("shell", ["pwsh", "powershell", "pwsh-preview"])
def test_powershell_logs_in_and_runs_the_probe_with_its_quotes_doubled(
    shell: str,
) -> None:
    run = _Shell(out=b"")

    _ = resolved({"SHELL": f"/opt/bin/{shell}"}, run=run)

    mark = _mark(run.argv[-1])
    assert run.argv == [
        f"/opt/bin/{shell}",
        "-Login",
        "-Command",
        (
            f"& '{sys.executable}' -I -c 'import json, os; print(''{mark}'' + "
            f"json.dumps(dict(os.environ)) + ''{mark}'')'"
        ),
    ]


def test_nushell_runs_the_probe_quoted_as_a_command() -> None:
    run = _Shell(out=b"")

    _ = resolved({"SHELL": "/opt/bin/nu"}, run=run)

    mark = _mark(run.argv[-1])
    assert run.argv == [
        "/opt/bin/nu",
        "-i",
        "-l",
        "-c",
        (
            f"^'{sys.executable}' -I -c 'import json, os; print(\"{mark}\" + "
            f'json.dumps(dict(os.environ)) + "{mark}")\''
        ),
    ]


def test_xonsh_runs_the_probe_s_python_itself() -> None:
    run = _Shell(out=b"")

    _ = resolved({"SHELL": "/opt/bin/xonsh"}, run=run)

    mark = _mark(run.argv[-1])
    assert run.argv[:-1] == ["/opt/bin/xonsh", "-i", "-l", "-c"]
    out = asyncio.run(_python(run.argv[-1], env={"ONLY": "this"}))
    assert re.search(f'^{mark}{{.*"ONLY": "this".*}}{mark}$', out.decode())


async def _python(code: str, *, env: dict[str, str]) -> bytes:
    """Return what this interpreter prints running ``code`` with ``env``."""
    child = await Child.start(
        sys.executable,
        "-I",
        "-c",
        code,
        stdout=asyncio.subprocess.PIPE,
        env=env,
    )
    out, _ = await child.process.communicate()
    return out


@pytest.mark.parametrize(
    ("env", "passwd", "shell"),
    [
        ({"SHELL": "/bin/zsh"}, "/bin/ksh", "/bin/zsh"),
        ({}, "/bin/ksh", "/bin/ksh"),
        ({"SHELL": ""}, "/bin/ksh", "/bin/ksh"),
        ({}, "", "sh"),
        ({}, None, "sh"),
        ({"SHELL": "/bin/false"}, "/bin/ksh", "/bin/bash"),
    ],
)
def test_the_shell_is_shells_else_the_passwd_entrys_else_sh(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    passwd: str | None,
    shell: str,
) -> None:
    """``/bin/false``, set to bar logins, is run as ``/bin/bash``."""
    monkeypatch.setattr(pwd, "getpwuid", _Passwd(passwd))
    run = _Shell(out=b"")

    _ = resolved(env, run=run)

    assert run.argv[0] == shell


class _Passwd:
    """Stands in for ``getpwuid``: an entry holding ``shell``; ``None`` has none."""

    def __init__(self, shell: str | None) -> None:
        self.shell = shell

    def __call__(self, uid: int) -> pwd.struct_passwd:
        if self.shell is None:
            raise KeyError(uid)
        return pwd.struct_passwd(("ada", "x", uid, 20, "", "/home/ada", self.shell))


@pytest.mark.parametrize(
    ("setting", "timeout_sec"),
    [
        (None, 10.0),
        ("30", 30.0),
        ("2.5", 2.5),
        ("0.5", 1.0),
        ("-4", 1.0),
        ("500", 120.0),
        ("inf", 120.0),
        ("nan", 10.0),
        ("ten", 10.0),
        ("", 10.0),
    ],
)
def test_the_wait_is_ten_seconds_or_the_setting_held_to_1_to_120(
    setting: str | None,
    timeout_sec: float,
) -> None:
    run = _Shell(out=b"")
    env = {"SHELL": "/bin/sh"}
    if setting is not None:
        env["KNOWOP_SHELL_ENV_TIMEOUT"] = setting

    _ = resolved(env, run=run)

    assert run.timeout_sec == timeout_sec


def test_a_shell_that_outlasts_the_wait_is_refused_as_vs_code_says() -> None:
    run = _Shell(raises=TimeoutError())

    with pytest.raises(ShellEnvError) as refused:
        _ = resolved({"SHELL": "/bin/zsh"}, run=run)

    assert str(refused.value) == (
        "Unable to resolve your shell environment in a reasonable time. Please "
        "review your shell configuration and restart."
    )


def test_a_shell_that_cannot_start_is_refused_with_why() -> None:
    run = _Shell(raises=FileNotFoundError(2, "No such file or directory", "/no/sh"))

    with pytest.raises(ShellEnvError) as refused:
        _ = resolved({"SHELL": "/no/sh"}, run=run)

    assert str(refused.value) == (
        "Unable to resolve your shell environment: [Errno 2] No such file or "
        "directory: '/no/sh'"
    )


@pytest.mark.parametrize(
    ("code", "said"),
    [(1, "code 1, signal null"), (-15, "code null, signal SIGTERM")],
)
def test_a_shell_that_fails_is_refused_with_its_exit(code: int, said: str) -> None:
    run = _Shell(code=code, out=b"")

    with pytest.raises(ShellEnvError) as refused:
        _ = resolved({"SHELL": "/bin/zsh"}, run=run)

    assert str(refused.value) == (
        "Unable to resolve your shell environment: Unexpected exit code from "
        f"spawned shell ({said})"
    )


def test_output_with_no_marked_environment_resolves_to_none() -> None:
    run = _Shell(out=b'{"PATH": "/x"}\n')

    assert resolved({"SHELL": "/bin/zsh"}, run=run) == {}


def _marked_garbage(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_sec: float,
) -> tuple[int, bytes]:
    """Answer as a shell whose marked output holds a list where a string goes."""
    del env, timeout_sec
    mark = _mark(argv[-1])
    return 0, f'{mark}{{"TOKEN": ["sentinel"]}}{mark}'.encode()


def test_a_marked_environment_that_is_no_json_object_is_refused_naming_no_value() -> (
    None
):
    """Its text may hold a secret, so the refusal quotes none of it."""
    with pytest.raises(ShellEnvError) as refused:
        _ = resolved({"SHELL": "/bin/zsh"}, run=_marked_garbage)

    assert str(refused.value) == (
        "Unable to resolve your shell environment: its output is not a JSON object "
        "of strings"
    )


def test_windows_resolves_nothing_and_runs_no_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    run = _Shell(raises=AssertionError("a shell ran"))

    assert resolved({"SHELL": "/bin/zsh"}, run=run) == {}


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
