"""The connect services, against a recording stand-in for launchctl and systemctl."""

from __future__ import annotations

from functools import partial
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast, override

import os
import plistlib
import shlex
import shutil
import stat
import subprocess
import sys

from trackinizer.client.errors import ClientError
from trackinizer.lib.userdirs import config_dir, data_dir, state_dir
from treekle import from_plain

import pytest

from knowop import macos_app, menubar, service
from knowop.service import Connect, Services


if TYPE_CHECKING:
    from collections.abc import Sequence

    from trackinizer.lib.posix.systemd import Run


_SERVER: Final = "https://acme.knowop.ai"
_TAG: Final = service.server_tag(_SERVER)
_LABEL: Final = f"ai.rekursiv.knowop.connect.ada-mac.{_TAG}"
_UNIT: Final = f"knowop-connect-ada-mac-{_TAG}.service"
_ADA: Final = Connect(name="ada-mac", server=_SERVER, flags=("--sandbox",))
_KEY: Final = "trax_" + "k" * 43
_MENUBAR: Final = "ai.rekursiv.knowop.menubar"


class _Manager:
    """Stands in for launchctl, systemctl, loginctl and uv: records each command.

    Each answers ``(0, "")`` unless its subcommand, read past an ``env`` that sets
    variables first, is scripted; ``uv`` is not on ``PATH`` (127) unless ``cache``
    scripts ``uv cache dir``. Its commands, and those for the menu bar agent, are kept
    apart from the connect agents'.
    """

    def __init__(self, **answers: tuple[int, str]) -> None:
        self.answers = answers
        self.calls: list[list[str]] = []
        self.uv: list[list[str]] = []
        self.menubar: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> tuple[int, str]:
        if argv[0] == "uv":
            self.uv.append(list(argv))
            return self.answers.get("cache", (127, ""))
        (self.menubar if any(_MENUBAR in word for word in argv) else self.calls).append(
            list(argv),
        )
        if argv[0] == "env":
            argv = [each for each in argv[1:] if "=" not in each]
        verb = argv[2] if argv[1] == "--user" else argv[1]
        return self.answers.get(verb.replace("-", "_"), (0, ""))


@pytest.fixture(autouse=True)
def _shell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Give the installing shell a known environment, secrets among it."""
    for name in list(os.environ):
        if name.startswith(("LC_", "TRAX_", "KNOWOP_", "TRACKINIZER_")):
            monkeypatch.delenv(name)
    for name in ("SAGENT_PROVIDER", "SAGENT_ALLOW_PROVIDERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    for name, value in _env(tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LC_TRAX_SERVER", _SERVER)
    monkeypatch.setenv("TRACKINIZER_TOKEN", _KEY)
    monkeypatch.setenv("KNOWOP_DEBUG", "1")
    monkeypatch.setenv("EDITOR", "vim")


def _env(tmp_path: Path) -> dict[str, str]:
    """Return what a service's environment copies of the installing shell's."""
    return {
        "HOME": str(tmp_path / "home"),
        "LANG": "en_US.UTF-8",
        "LC_CTYPE": "UTF-8",
        "PATH": "/opt/homebrew/bin:/usr/bin:/bin",
        # Where the shell finds knowop's login and the host's credential.
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
    }


def _definition_environment(
    path: Path,
    manager: Literal["launchd", "systemd"],
) -> dict[str, str]:
    """Return the environment written to a launchd plist or systemd unit."""
    if manager == "launchd":
        return from_plain(
            cast(
                dict[str, str],
                plistlib.loads(path.read_bytes())["EnvironmentVariables"],
            ),
            dict[str, str],
        )
    return dict(
        word.split("=", maxsplit=1)
        for line in path.read_text().splitlines()
        if line.startswith("Environment=")
        for word in shlex.split(line.removeprefix("Environment="))
    )


def _launcher_program(launcher: Path) -> list[str]:
    """Return the program a launcher runs: its ``exec`` line, less ``"$@"``."""
    (line,) = [
        each for each in launcher.read_text().splitlines() if each.startswith("exec ")
    ]
    return shlex.split(line)[1:-1]


def _argv(log: Path) -> list[str]:
    """Return what ``_ADA``'s service runs: this interpreter, its knowop package."""
    return [
        sys.executable,
        "-P",
        "-m",
        service.__name__.rpartition(".")[0],
        "connect",
        _SERVER,
        "--sandbox",
        "--name",
        "ada-mac",
        "--log-file",
        str(log),
    ]


def test_a_launchd_agent_runs_this_knowop_with_its_flags_and_the_shells_paths(
    tmp_path: Path,
) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    path = tmp_path / "agents" / f"{_LABEL}.plist"
    log = state_dir() / "rekursiv-ai" / "knowop" / "connect" / f"ada-mac-{_TAG}.log"
    assert plistlib.loads(path.read_bytes()) == {
        "Label": _LABEL,
        "ProgramArguments": [
            str(data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"),
            *_argv(log)[4:],
        ],
        "EnvironmentVariables": _env(tmp_path),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }
    # Login Items shows the agent by its program's name: the launcher, which runs this.
    assert (
        _launcher_program(
            data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop",
        )
        == _argv(log)[:4]
    )
    assert (
        stat.S_IMODE(
            (data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop")
            .stat()
            .st_mode,
        )
        == 0o755
    )


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_service_keeps_provider_selection_but_no_other_sagent_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manager: Literal["launchd", "systemd"],
) -> None:
    monkeypatch.setenv("SAGENT_PROVIDER", "openai-sub")
    monkeypatch.setenv("SAGENT_ALLOW_PROVIDERS", "asub,acli,osub,gsub,gcli")
    monkeypatch.setenv("SAGENT_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-service-variable")

    Services(manager=manager, folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    env = _definition_environment(_installed(tmp_path, manager), manager)
    assert env["SAGENT_PROVIDER"] == "openai-sub"
    assert env["SAGENT_ALLOW_PROVIDERS"] == "asub,acli,osub,gsub,gcli"
    assert "SAGENT_LOG_LEVEL" not in env
    assert "OPENAI_API_KEY" not in env


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_service_keeps_only_the_explicit_tool_capacity_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manager: Literal["launchd", "systemd"],
) -> None:
    limits = {
        "KNOWOP_TOOL_ACTIVE_CALLS": "64",
        "KNOWOP_TOOL_QUEUED_CALLS": "512",
        "KNOWOP_TOOL_QUEUED_MIB": "256",
    }
    for name, value in limits.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("KNOWOP_TOOLS_TOKEN", "not-retained")
    Services(manager=manager, folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    env = _definition_environment(_installed(tmp_path, manager), manager)
    assert {
        name: val for name, val in env.items() if name.startswith("KNOWOP_TOOL")
    } == limits


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_service_keeps_the_shell_environment_s_timeout_setting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manager: Literal["launchd", "systemd"],
) -> None:
    """The service resolves the login shell's environment, in the time set here."""
    monkeypatch.setenv("KNOWOP_SHELL_ENV_TIMEOUT", "30")

    Services(manager=manager, folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    env = _definition_environment(_installed(tmp_path, manager), manager)
    assert env["KNOWOP_SHELL_ENV_TIMEOUT"] == "30"


def test_a_systemd_unit_restarts_on_failure_within_limits_and_appends_to_the_log(
    tmp_path: Path,
) -> None:
    Services(manager="systemd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    unit = (tmp_path / "agents" / _UNIT).read_text().splitlines()
    log = state_dir() / "rekursiv-ai" / "knowop" / "connect" / f"ada-mac-{_TAG}.log"
    assert unit[:6] == [
        "[Unit]",
        f"Description=knowop connect ada-mac to {_SERVER}",
        "StartLimitIntervalSec=300",
        "StartLimitBurst=5",
        "",
        "[Service]",
    ]
    assert unit[7:] == [
        *(f'Environment="{name}={value}"' for name, value in _env(tmp_path).items()),
        "Restart=on-failure",
        "RestartSec=5",
        "SuccessExitStatus=130",
        "UMask=0077",
        f"StandardOutput=append:{log}",
        f"StandardError=append:{log}",
        "",
        "[Install]",
        "WantedBy=default.target",
    ]
    assert unit[6] == "ExecStart=" + " ".join(f'"{word}"' for word in _argv(log))
    assert Services(
        manager="systemd",
        folder=tmp_path / "agents",
        run=_Manager(),
    ).every() == [_ADA]


def test_a_shell_without_a_folder_variable_gives_the_service_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host then reads the platform's default folder, as the shell did."""
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", "")

    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    path = tmp_path / "agents" / f"{_LABEL}.plist"
    env = _definition_environment(path, "launchd")
    assert {k: v for k, v in _env(tmp_path).items() if k in env} == env
    assert {"XDG_CONFIG_HOME", "XDG_CACHE_HOME"} & set(env) == set()


def _uvx_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Manager:
    """Make this knowop 0.1.6 run as uvx runs it, from uv's cache; return the runner."""
    cache = tmp_path / "uv-cache"
    monkeypatch.setattr(sys, "prefix", str(cache / "archive-v0" / "Xk3q"))
    monkeypatch.setattr(shutil, "which", _on_homebrews_path)
    installed = {"knowop": "0.1.6"}
    monkeypatch.setattr(
        metadata,
        "version",
        partial(_installed_version, installed=installed),
    )
    return _Manager(cache=(0, f"{cache}\n"))


def test_a_knowop_uvx_runs_from_its_cache_is_served_by_uvx_at_that_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``uv cache clean`` deletes the cached interpreter; uvx fetches the version again."""
    run = _uvx_run(monkeypatch, tmp_path)

    Services(manager="launchd", folder=tmp_path / "agents", run=run).start(_ADA)

    path = tmp_path / "agents" / f"{_LABEL}.plist"
    log = state_dir() / "rekursiv-ai" / "knowop" / "connect" / f"ada-mac-{_TAG}.log"
    assert plistlib.loads(path.read_bytes())["ProgramArguments"] == [
        str(data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"),
        *_argv(log)[4:],
    ]
    assert _launcher_program(
        data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop",
    ) == ["/opt/homebrew/bin/uvx", "knowop@0.1.6"]
    assert run.uv == [["uv", "cache", "dir"]]


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_uvx_service_reads_back_as_the_same_connect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manager: Literal["launchd", "systemd"],
) -> None:
    services = Services(
        manager=manager,
        folder=tmp_path / "agents",
        run=_uvx_run(monkeypatch, tmp_path),
    )

    services.start(_ADA)

    assert services.every() == [_ADA]
    path = (
        (data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop")
        if manager == "launchd"
        else _installed(tmp_path, manager)
    )
    assert "knowop@0.1.6" in path.read_text()
    assert sys.executable not in path.read_text()


@pytest.mark.parametrize(
    "uv",
    [(0, "/home/ada/.cache/uv\n"), (127, "")],
    ids=["uv tool install", "no uv"],
)
def test_a_knowop_installed_outside_uvs_cache_is_served_by_its_own_interpreter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    uv: tuple[int, str],
) -> None:
    # Uvx is there to run it; this interpreter's prefix is not in uv's cache.
    monkeypatch.setattr(shutil, "which", _on_homebrews_path)
    run = _Manager(cache=uv)

    Services(manager="launchd", folder=tmp_path / "agents", run=run).start(_ADA)

    log = state_dir() / "rekursiv-ai" / "knowop" / "connect" / f"ada-mac-{_TAG}.log"
    assert (
        _launcher_program(
            data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop",
        )
        == _argv(log)[:4]
    )


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_definition_holds_no_secret_and_no_trax_or_knowop_variable(
    tmp_path: Path,
    manager: Literal["launchd", "systemd"],
) -> None:
    Services(manager=manager, folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    # Every definition: the menu bar agent's too.
    text = "".join(path.read_text() for path in (tmp_path / "agents").iterdir())
    assert [word for word in (_KEY, "KNOWOP_", "TRAX", "EDITOR") if word in text] == []


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_the_definition_is_world_readable_and_the_log_is_this_users_alone(
    tmp_path: Path,
    manager: Literal["launchd", "systemd"],
) -> None:
    before = os.umask(0o077)
    try:
        Services(manager=manager, folder=tmp_path / "agents", run=_Manager()).start(
            _ADA,
        )
    finally:
        os.umask(before)

    path = _installed(tmp_path, manager)
    log = state_dir() / "rekursiv-ai" / "knowop" / "connect" / f"ada-mac-{_TAG}.log"
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert stat.S_IMODE(log.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_definition_replaces_a_symlink_in_its_place_without_following_it(
    tmp_path: Path,
    manager: Literal["launchd", "systemd"],
) -> None:
    services = Services(manager=manager, folder=tmp_path / "agents", run=_Manager())
    services.start(_ADA)
    path = _installed(tmp_path, manager)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("keep")
    path.unlink()
    path.symlink_to(elsewhere)

    services.start(_ADA)

    assert (path.is_symlink(), elsewhere.read_text()) == (False, "keep")
    assert services.unchanged(_ADA)
    assert [p.name for p in (tmp_path / "agents").iterdir() if p.suffix == ".tmp"] == []


def test_a_first_launchd_start_enables_then_bootstraps_the_agent(
    tmp_path: Path,
) -> None:
    launchctl = _Manager(print=(113, "Could not find service"))

    Services(manager="launchd", folder=tmp_path / "agents", run=launchctl).start(_ADA)

    target = f"gui/{os.getuid()}/{_LABEL}"
    assert launchctl.calls == [
        ["launchctl", "enable", target],
        ["launchctl", "print", target],
        [
            "launchctl",
            "bootstrap",
            f"gui/{os.getuid()}",
            str(tmp_path / "agents" / f"{_LABEL}.plist"),
        ],
    ]


def test_a_loaded_agent_restarts_in_place_when_unchanged_and_reloads_when_changed(
    tmp_path: Path,
) -> None:
    services = Services(manager="launchd", folder=tmp_path / "agents", run=_Manager())
    services.start(_ADA)
    target = f"gui/{os.getuid()}/{_LABEL}"
    plist = str(tmp_path / "agents" / f"{_LABEL}.plist")
    again = _Manager()
    changed = _Manager()

    Services(manager="launchd", folder=tmp_path / "agents", run=again).start(_ADA)
    Services(manager="launchd", folder=tmp_path / "agents", run=changed).start(
        Connect(name="ada-mac", server=_SERVER),
    )

    assert again.calls[1:] == [
        ["launchctl", "print", target],
        ["launchctl", "kickstart", "-k", target],
    ]
    assert changed.calls[1:] == [
        ["launchctl", "print", target],
        ["launchctl", "bootout", target],
        ["launchctl", "bootstrap", f"gui/{os.getuid()}", plist],
    ]


class _Busy(_Manager):
    """Answers ``bootstrap`` 5 its first ``times``, as launchd does while it still holds
    the label a ``bootout`` let go of.
    """

    def __init__(self, times: int) -> None:
        super().__init__()
        self.times = times

    @override
    def __call__(self, argv: Sequence[str]) -> tuple[int, str]:
        answer = super().__call__(argv)
        if argv[1] == "bootstrap" and self.times:
            self.times -= 1
            return 5, "Bootstrap failed: 5: Input/output error"
        return answer


@pytest.mark.parametrize(("busy", "tries"), [(2, 3), (25, 20)])
def test_a_reload_bootstraps_again_while_launchd_still_holds_the_old_agent(
    tmp_path: Path,
    busy: int,
    tries: int,
) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    manager = _Busy(busy)
    waited: list[float] = []
    reload = Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=manager,
        wait=waited.append,
    )

    if busy < tries:
        reload.start(Connect(name="ada-mac", server=_SERVER))
    else:
        with pytest.raises(ClientError, match="failed with exit 5: Bootstrap failed"):
            reload.start(Connect(name="ada-mac", server=_SERVER))

    assert [call[1] for call in manager.calls].count("bootstrap") == tries
    assert waited == [0.25] * (tries - 1)


def test_a_systemd_start_reloads_enables_clears_a_crash_loop_and_restarts(
    tmp_path: Path,
) -> None:
    systemctl = _Manager(reset_failed=(1, "Unit not failed"))

    Services(manager="systemd", folder=tmp_path / "agents", run=systemctl).start(_ADA)

    assert systemctl.calls == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", _UNIT],
        ["systemctl", "--user", "reset-failed", _UNIT],
        ["systemctl", "--user", "restart", _UNIT],
    ]


def test_a_command_that_fails_is_named_with_what_it_said(tmp_path: Path) -> None:
    launchctl = _Manager(bootstrap=(5, "Bootstrap failed: 5: Input/output error\n"))

    with pytest.raises(ClientError) as err:
        Services(
            manager="launchd",
            folder=tmp_path / "agents",
            run=launchctl,
            wait=lambda _: None,
        ).start(_ADA)

    assert str(err.value) == (
        f"launchctl bootstrap gui/{os.getuid()} "
        f"{tmp_path / 'agents' / f'{_LABEL}.plist'} failed with exit 5: "
        "Bootstrap failed: 5: Input/output error"
    )


def test_removing_a_loaded_agent_boots_it_out_and_deletes_its_definition(
    tmp_path: Path,
) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launchctl = _Manager()

    assert Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=launchctl,
    ).remove("ada-mac", _SERVER)

    target = f"gui/{os.getuid()}/{_LABEL}"
    assert launchctl.calls == [
        ["launchctl", "print", target],
        ["launchctl", "bootout", target],
    ]
    assert list((tmp_path / "agents").iterdir()) == []


def test_removing_an_agent_launchd_no_longer_holds_deletes_it_alone(
    tmp_path: Path,
) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launchctl = _Manager(print=(113, ""))

    assert Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=launchctl,
    ).remove("ada-mac", _SERVER)

    assert [call[1] for call in launchctl.calls] == ["print"]
    assert list((tmp_path / "agents").iterdir()) == []


def test_stopping_boots_out_each_connect_agent_and_keeps_its_definition(
    tmp_path: Path,
) -> None:
    gpu = Connect(name="gpu1", server="https://other.example")
    for each in (_ADA, gpu):
        Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(
            each,
        )
    kept = sorted((tmp_path / "agents").iterdir())
    launchctl = _Manager()

    Services(manager="launchd", folder=tmp_path / "agents", run=launchctl).stop()

    targets = sorted(
        f"gui/{os.getuid()}/ai.rekursiv.knowop.connect.{each.name}.{tag}"
        for each, tag in ((_ADA, _TAG), (gpu, service.server_tag(gpu.server)))
    )
    assert launchctl.calls == [
        call
        for target in targets
        for call in (["launchctl", "print", target], ["launchctl", "bootout", target])
    ]
    assert launchctl.menubar == []
    assert sorted((tmp_path / "agents").iterdir()) == kept


def test_stopping_leaves_an_agent_launchd_no_longer_holds(tmp_path: Path) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launchctl = _Manager(print=(113, ""))

    Services(manager="launchd", folder=tmp_path / "agents", run=launchctl).stop()

    assert [call[1] for call in launchctl.calls] == ["print"]


def test_removing_a_unit_disables_and_stops_it_then_reloads_systemd(
    tmp_path: Path,
) -> None:
    Services(manager="systemd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    systemctl = _Manager()

    assert Services(
        manager="systemd",
        folder=tmp_path / "agents",
        run=systemctl,
    ).remove("ada-mac", _SERVER)

    assert systemctl.calls == [
        ["systemctl", "--user", "disable", "--now", _UNIT],
        ["systemctl", "--user", "daemon-reload"],
    ]
    assert list((tmp_path / "agents").iterdir()) == []


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_removing_what_is_not_installed_runs_nothing(
    tmp_path: Path,
    manager: Literal["launchd", "systemd"],
) -> None:
    run = _Manager()

    assert not Services(manager=manager, folder=tmp_path / "agents", run=run).remove(
        "ada-mac",
        _SERVER,
    )

    assert run.calls == []


# Each file given the knowop icon is added to ``iconed``.
def _menu_bar(
    tmp_path: Path,
    run: _Manager,
    problem: str | None = None,
    *,
    iconed: list[Path] | None = None,
) -> Services:
    """Return launchd's services, whose Python can start the menu bar unless ``problem``."""
    return Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=run,
        menubar_problem=lambda: problem,
        set_icon=([] if iconed is None else iconed).append,
    )


def test_showing_the_menu_bar_installs_its_agent_and_starts_it_only_once_ended(
    tmp_path: Path,
) -> None:
    first = _Manager(print=(113, "Could not find service"))
    again = _Manager()

    assert _menu_bar(tmp_path, first).show_menu_bar() is None
    assert _menu_bar(tmp_path, again).show_menu_bar() is None

    path = tmp_path / "agents" / f"{_MENUBAR}.plist"
    log = state_dir() / "rekursiv-ai" / "knowop" / "menubar.log"
    package = service.__name__.rpartition(".")[0]
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop menu bar"
    assert plistlib.loads(path.read_bytes()) == {
        "Label": _MENUBAR,
        "ProgramArguments": [str(launcher), "menubar"],
        "EnvironmentVariables": _env(tmp_path),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 10,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }
    target = f"gui/{os.getuid()}/{_MENUBAR}"
    assert first.menubar == [
        ["launchctl", "enable", target],
        ["launchctl", "print", target],
        ["launchctl", "bootstrap", f"gui/{os.getuid()}", str(path)],
    ]
    # Started if it ended (Quit), never restarted while it runs.
    assert again.menubar[-1] == ["launchctl", "kickstart", target]
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert _launcher_program(launcher) == [sys.executable, "-P", "-m", package]


def test_a_menu_bar_an_older_knowop_started_starts_again_on_the_new_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pull or an upgrade rewrites no definition, yet the menu bar must take it."""
    monkeypatch.setattr(service, "knowop_version", lambda: "1111111")
    _menu_bar(tmp_path, _Manager()).show_menu_bar()
    same, newer = _Manager(), _Manager()

    _menu_bar(tmp_path, same).show_menu_bar()
    monkeypatch.setattr(service, "knowop_version", lambda: "2222222")
    _menu_bar(tmp_path, newer).show_menu_bar()

    target = f"gui/{os.getuid()}/{_MENUBAR}"
    path = tmp_path / "agents" / f"{_MENUBAR}.plist"
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop menu bar"
    assert launcher.read_text().splitlines()[:3] == [
        "#!/bin/sh",
        "# knowop connect writes it: launchd runs knowop through it, under its name.",
        "# knowop 2222222",
    ]
    assert same.menubar[-1] == ["launchctl", "kickstart", target]
    assert newer.menubar[-2:] == [
        ["launchctl", "bootout", target],
        ["launchctl", "bootstrap", f"gui/{os.getuid()}", str(path)],
    ]


def test_a_menu_bar_this_python_cannot_start_is_said_and_not_left_installed(
    tmp_path: Path,
) -> None:
    _menu_bar(tmp_path, _Manager()).show_menu_bar()
    run = _Manager()

    said = _menu_bar(tmp_path, run, "No module named 'AppKit'").show_menu_bar()

    assert said == "No module named 'AppKit'"
    assert list((tmp_path / "agents").iterdir()) == []
    assert [call[1] for call in run.menubar] == ["print", "bootout"]


def test_the_menu_bar_goes_with_the_last_connect_agent(tmp_path: Path) -> None:
    gpu = Connect(name="gpu1", server="https://other.example")
    services = _menu_bar(tmp_path, _Manager())
    services.start(_ADA)
    services.start(gpu)
    services.show_menu_bar()
    first, last = _Manager(), _Manager()

    _menu_bar(tmp_path, first).remove("ada-mac", _SERVER)
    kept = sorted(path.name for path in (tmp_path / "agents").iterdir())
    _menu_bar(tmp_path, last).remove("gpu1", gpu.server)

    assert (first.menubar, kept[-1]) == ([], f"{_MENUBAR}.plist")
    target = f"gui/{os.getuid()}/{_MENUBAR}"
    assert last.menubar == [
        ["launchctl", "print", target],
        ["launchctl", "bootout", target],
    ]
    assert list((tmp_path / "agents").iterdir()) == []
    assert list((data_dir() / "rekursiv-ai" / "knowop" / "launchers").iterdir()) == []


@pytest.mark.parametrize(
    "problem",
    [None, "No module named 'AppKit'"],
    ids=["AppKit", "none"],
)
def test_each_agent_runs_through_a_launcher_named_for_it_with_knowops_icon(
    tmp_path: Path,
    problem: str | None,
) -> None:
    """Login Items shows an agent by its program's file name, with that file's icon."""
    iconed: list[Path] = []
    services = _menu_bar(tmp_path, _Manager(), problem, iconed=iconed)

    services.start(_ADA)
    services.show_menu_bar()

    launchers = data_dir() / "rekursiv-ai" / "knowop" / "launchers"
    shown = [launchers / "knowop", launchers / "knowop menu bar"]
    agents = sorted((tmp_path / "agents").iterdir())
    programs = [plistlib.loads(p.read_bytes())["ProgramArguments"][0] for p in agents]
    # Where AppKit does not import, there is no icon, and no menu bar.
    assert programs == [str(each) for each in shown][: 1 if problem is not None else 2]
    assert iconed == ([] if problem is not None else shown)


def test_a_launcher_runs_knowop_with_the_arguments_launchd_gives_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stands in for this interpreter: prints each argument it is run with, one a line.
    shown = tmp_path / "python"
    shown.write_text('#!/bin/sh\nfor each; do echo "[$each]"; done\n')
    shown.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(shown))
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"

    done = subprocess.run(  # noqa: S603 -- the launcher just written, fixed words.
        [launcher, "connect", "a b"],
        capture_output=True,
        text=True,
        check=True,
    )

    package = service.__name__.rpartition(".")[0]
    assert done.stdout.splitlines() == [
        "[-P]",
        "[-m]",
        f"[{package}]",
        "[connect]",
        "[a b]",
    ]


@pytest.mark.cli_python_subprocess
def test_a_module_planted_at_home_does_not_run_under_a_launcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "textwrap.py").write_text("print('planted')\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, sys.path)))
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"

    done = subprocess.run(  # noqa: S603 -- the launcher just written, fixed words.
        [launcher, "--help"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "planted" not in done.stdout


def test_a_launcher_starts_knowop_at_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown = tmp_path / "python"
    shown.write_text("#!/bin/sh\npwd -P\n")
    shown.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(shown))
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"

    done = subprocess.run(  # noqa: S603 -- the launcher just written, fixed words.
        [launcher, "connect"],
        capture_output=True,
        text=True,
        check=True,
        cwd="/",
    )

    assert done.stdout.strip() == str(home.resolve())


def test_a_launcher_runs_knowop_under_the_app_that_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def install(app: Path, run: Run) -> None:
        # Stands in for the app: answers its probe, and prints what it is told to run.
        del run
        executable = app / "Contents" / "MacOS" / "KnowOp"
        executable.parent.mkdir(parents=True)
        executable.write_text('#!/bin/sh\nfor each; do echo "[$each]"; done\n')
        executable.chmod(0o755)

    monkeypatch.setattr(sys, "executable", "/the/python")
    Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=_Manager(),
        install_app=install,
    ).start(_ADA)
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"

    done = subprocess.run(  # noqa: S603 -- the launcher just written, fixed words.
        [launcher, "connect"],
        capture_output=True,
        text=True,
        check=True,
    )

    app = data_dir() / "rekursiv-ai" / "knowop" / "KnowOp.app"
    package = service.__name__.rpartition(".")[0]
    assert done.stdout.splitlines() == [
        "[-I]",
        "[-S]",
        f"[{app / 'Contents' / 'Resources' / 'keep.py'}]",
        "[/the/python]",
        "[-P]",
        "[-m]",
        f"[{package}]",
        "[connect]",
    ]


def test_a_launcher_changed_since_is_not_the_service_as_installed(
    tmp_path: Path,
) -> None:
    services = _menu_bar(tmp_path, _Manager())
    services.start(_ADA)
    launcher = data_dir() / "rekursiv-ai" / "knowop" / "launchers" / "knowop"
    launcher.write_text('#!/bin/sh\nexec /old/python -m knowop "$@"\n')

    changed = services.unchanged(_ADA)
    services.start(_ADA)

    assert (changed, services.unchanged(_ADA)) == (False, True)


def test_systemd_has_no_menu_bar(tmp_path: Path) -> None:
    run = _Manager()
    services = Services(manager="systemd", folder=tmp_path / "agents", run=run)

    services.start(_ADA)

    assert (services.show_menu_bar(), services.menu_bar(), run.menubar) == (
        None,
        None,
        [],
    )
    assert [p.name for p in (tmp_path / "agents").iterdir()] == [_UNIT]


@pytest.mark.parametrize(
    ("printed", "state"),
    [
        ("\tstate = running\n\tpid = 87559\n", "running"),
        (
            "\tstate = not running\n\tlast exit code = 0\n",
            "stopped; knowop connect starts it",
        ),
        (
            "\tstate = waiting\n\tlast exit code = (never exited)\n",
            "stopped; knowop connect starts it",
        ),
        (
            "\tstate = spawn scheduled\n\tlast exit code = 1\n",
            "failing, exit 1: ModuleNotFoundError: No module named 'AppKit'",
        ),
    ],
    ids=["running", "quit", "not yet started", "failing"],
)
def test_the_menu_bar_says_whether_it_runs_and_why_it_fails(
    tmp_path: Path,
    printed: str,
    state: str,
) -> None:
    _menu_bar(tmp_path, _Manager()).show_menu_bar()
    log = state_dir() / "rekursiv-ai" / "knowop" / "menubar.log"
    log.write_text(
        "Traceback (most recent call last):\n  ...\n" * 900
        + "ModuleNotFoundError: No module named 'AppKit'\n",
    )

    assert _menu_bar(tmp_path, _Manager(print=(0, printed))).menu_bar() == state


def test_no_menu_bar_installed_says_nothing(tmp_path: Path) -> None:
    run = _Manager()

    assert _menu_bar(tmp_path, run).menu_bar() is None
    assert run.menubar == []


@pytest.mark.parametrize("log_exists", [False, True], ids=["missing", "empty"])
def test_a_failed_menu_bar_reports_its_exit_code_without_log_output(
    tmp_path: Path,
    log_exists: bool,
) -> None:
    _menu_bar(tmp_path, _Manager()).show_menu_bar()
    log = state_dir() / "rekursiv-ai" / "knowop" / "menubar.log"
    if not log_exists:
        log.unlink()
    run = _Manager(print=(0, "\tstate = spawn scheduled\n\tlast exit code = 1\n"))

    assert _menu_bar(tmp_path, run).menu_bar() == "failing, exit 1: "


def _installed(tmp_path: Path, manager: Literal["launchd", "systemd"]) -> Path:
    """Return where ``_ADA``'s definition is installed under ``manager``."""
    return tmp_path / "agents" / (f"{_LABEL}.plist" if manager == "launchd" else _UNIT)


def test_a_definition_that_does_not_stop_stays(tmp_path: Path) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)

    with pytest.raises(ClientError, match="bootout"):
        Services(
            manager="launchd",
            folder=tmp_path / "agents",
            run=_Manager(bootout=(5, "")),
        ).remove("ada-mac", _SERVER)

    assert [p.name for p in (tmp_path / "agents").iterdir()] == [f"{_LABEL}.plist"]


def test_each_installed_agent_reads_back_with_whether_login_items_turned_it_off(
    tmp_path: Path,
) -> None:
    gpu = Connect(name="gpu1", server="https://other.example", flags=("--jobs",))
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(gpu)
    launchctl = _Manager(
        print_disabled=(
            0,
            (
                "disabled services = {\n"
                '\t"com.apple.Siri" => disabled\n'
                f'\t"{_LABEL}" => disabled\n'
                f'\t"ai.rekursiv.knowop.connect.gpu1.{service.server_tag(gpu.server)}"'
                " => enabled\n}\n"
            ),
        ),
    )

    assert Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=launchctl,
    ).every() == [
        Connect(name="ada-mac", server=_SERVER, flags=("--sandbox",), disabled=True),
        gpu,
    ]
    assert launchctl.calls == [["launchctl", "print-disabled", f"gui/{os.getuid()}"]]


def test_an_older_macos_says_true_for_a_disabled_agent(tmp_path: Path) -> None:
    Services(manager="launchd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    launchctl = _Manager(print_disabled=(0, f'\t"{_LABEL}" => true\n'))

    assert [
        c.disabled
        for c in Services(
            manager="launchd",
            folder=tmp_path / "agents",
            run=launchctl,
        ).every()
    ] == [True]


def test_each_installed_unit_reads_back_with_whether_it_is_disabled(
    tmp_path: Path,
) -> None:
    Services(manager="systemd", folder=tmp_path / "agents", run=_Manager()).start(_ADA)
    systemctl = _Manager(list_unit_files=(0, f"{_UNIT} disabled enabled\n"))

    assert Services(
        manager="systemd",
        folder=tmp_path / "agents",
        run=systemctl,
    ).every() == [
        Connect(name="ada-mac", server=_SERVER, flags=("--sandbox",), disabled=True),
    ]
    assert systemctl.calls == [
        ["systemctl", "--user", "list-unit-files", "--no-legend", "knowop-connect-*"],
    ]


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_no_service_installed_asks_the_manager_nothing(
    tmp_path: Path,
    manager: Literal["launchd", "systemd"],
) -> None:
    run = _Manager()

    assert Services(manager=manager, folder=tmp_path / "agents", run=run).every() == []

    assert run.calls == []


def test_a_unit_keeps_every_character_systemd_would_otherwise_read_as_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    odd = 'https://x.example/a b%c$d"e\\"f'
    monkeypatch.setenv("LANG", "50%$HOME\\x")
    services = Services(manager="systemd", folder=tmp_path / "agents", run=_Manager())
    connect = Connect(name="ada-mac", server=odd, flags=("--job-results-max", "1G"))

    services.start(connect)

    assert services.every() == [connect]
    [unit] = (tmp_path / "agents").glob("*.service")
    lines = unit.read_text().splitlines()
    # Systemd reads C escapes in a quoted word, ``$`` only in ExecStart.
    assert 'Environment="LANG=50%%$HOME\\\\x"' in lines
    assert any(' "https://x.example/a b%%c$$d\\"e\\\\\\"f" ' in line for line in lines)


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_definition_is_unchanged_until_a_flag_or_the_shell_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manager: Literal["launchd", "systemd"],
) -> None:
    services = Services(manager=manager, folder=tmp_path / "agents", run=_Manager())
    assert not services.unchanged(_ADA)
    services.start(_ADA)

    assert services.unchanged(_ADA)
    assert not services.unchanged(Connect(name="ada-mac", server=_SERVER))
    monkeypatch.setenv("PATH", "/usr/bin")
    assert not services.unchanged(_ADA)


@pytest.mark.parametrize(
    ("answer", "off"),
    [((0, "Linger=no\n"), True), ((0, "Linger=yes\n"), False), ((1, ""), False)],
    ids=["off", "on", "no loginctl"],
)
def test_systemd_says_when_lingering_is_off(
    tmp_path: Path,
    answer: tuple[int, str],
    off: bool,
) -> None:
    loginctl = _Manager(show_user=answer)

    assert (
        Services(
            manager="systemd",
            folder=tmp_path / "agents",
            run=loginctl,
        ).linger_off()
        is off
    )
    assert loginctl.calls[0][:2] == ["loginctl", "show-user"]
    assert loginctl.calls[0][3:] == ["-p", "Linger"]


def test_launchd_keeps_an_agent_across_logouts_and_asks_nothing(tmp_path: Path) -> None:
    run = _Manager()

    assert not Services(
        manager="launchd",
        folder=tmp_path / "agents",
        run=run,
    ).linger_off()
    assert run.calls == []


def test_a_mac_has_launchd_with_the_users_launch_agents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    run = _Manager()

    # It alone asks AppKit whether the menu bar can start, and sets the icon.
    assert service.here(run) == Services(
        manager="launchd",
        folder=tmp_path / "home" / "Library" / "LaunchAgents",
        run=run,
        menubar_problem=menubar.problem,
        set_icon=menubar.set_icon,
        install_app=macos_app.install,
    )
    assert run.calls == []


@pytest.mark.parametrize(
    ("answer", "found"),
    [((0, "HOME=/home/ada\n"), True), ((1, "Failed to connect to bus"), False)],
    ids=["user manager", "none"],
)
def test_linux_has_systemd_only_where_its_user_manager_answers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    answer: tuple[int, str],
    found: bool,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    run = _Manager(show_environment=answer)

    services = service.here(run, logind=tmp_path)

    expected = Services(
        manager="systemd",
        folder=config_dir()
        / "systemd"
        / "user",  # house-ignore[userdirs-namespace] -- systemd's own folder of a user's units, a vendor's namespace (AGENTS.md rule 1).
        run=run,
    )
    assert services == (expected if found else None)


def test_a_login_without_a_runtime_dir_reaches_the_lingering_manager_through_logind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    (tmp_path / str(os.getuid())).mkdir()
    run = _Manager()

    services = service.here(run, logind=tmp_path)
    assert services is not None
    services.run(["systemctl", "--user", "daemon-reload"])

    runtime = f"XDG_RUNTIME_DIR={tmp_path / str(os.getuid())}"
    assert services.manager == "systemd"
    assert run.calls == [
        ["env", runtime, "systemctl", "--user", "show-environment"],
        [
            "env",
            runtime,
            "systemctl",
            "--user",
            "show",
            "--property=UnitPath",
            "--value",
        ],
        ["env", runtime, "systemctl", "--user", "daemon-reload"],
    ]


@pytest.mark.parametrize(
    ("unit_path", "folder"),
    [
        (
            (
                0,
                (
                    "/srv/ada/.config/systemd/user.control /run/user/1000/systemd/transient"
                    " /srv/ada/.config/systemd/user /etc/systemd/user"
                    " /run/user/1000/systemd/user /usr/lib/systemd/user\n"
                ),
            ),
            "/srv/ada/.config/systemd/user",
        ),
        ((1, "Failed to connect to bus"), None),
    ],
    ids=["as systemd says", "it says nothing"],
)
def test_units_go_where_the_manager_reads_them_not_where_the_shell_moved_its_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    unit_path: tuple[int, str],
    folder: str | None,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    run = _Manager(show=unit_path)

    services = service.here(run, logind=tmp_path)

    assert services is not None
    assert (
        services.folder
        == (
            Path(folder)
            if folder is not None
            else config_dir()
            / "systemd"
            / "user"  # house-ignore[userdirs-namespace] -- systemd's own folder of a user's units, a vendor's namespace (AGENTS.md rule 1).
        )
    )


def test_a_servers_tag_ignores_a_trailing_slash_and_tells_servers_apart() -> None:
    assert service.server_tag(f"{_SERVER}/") == _TAG
    assert service.server_tag("https://other.example") != _TAG
    assert len(_TAG) == 8
    assert int(_TAG, 16) >= 0


@pytest.mark.parametrize(
    ("installed", "version"),
    [({"knowop": "0.1.6"}, "0.1.6"), ({}, "9f3c" * 10)],
    ids=["installed", "source checkout"],
)
def test_the_version_is_the_installed_knowops_or_the_checkouts_commit(
    monkeypatch: pytest.MonkeyPatch,
    installed: dict[str, str],
    version: str,
) -> None:
    monkeypatch.setattr(
        metadata,
        "version",
        partial(_installed_version, installed=installed),
    )
    monkeypatch.setattr(service, "build_sha", lambda: "9f3c" * 10)

    assert service.knowop_version() == version


def test_a_log_under_5_mib_is_left_alone(tmp_path: Path) -> None:
    log = tmp_path / "ada-mac.log"
    log.write_bytes(b"x" * (5 * 2**20 - 1))

    service.rotate_log(log)

    assert log.stat().st_size == 5 * 2**20 - 1
    assert not log.with_name("ada-mac.log.1").exists()


def test_a_full_log_is_copied_aside_and_emptied_where_its_writer_appends(
    tmp_path: Path,
) -> None:
    log = tmp_path / "ada-mac.log"
    before = os.open(log.with_name("ada-mac.log.1"), os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(before, b"the copy before, longer than nothing")
    os.close(before)
    # As launchd and systemd open it: for appending, held across the rotation.
    writer = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(writer, b"x" * (5 * 2**20 - 6) + b"\nlast\n")

        service.rotate_log(log)
        os.write(writer, b"next\n")
    finally:
        os.close(writer)

    kept = log.with_name("ada-mac.log.1")
    assert kept.read_bytes().endswith(b"\nlast\n")
    assert kept.stat().st_size == 5 * 2**20
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert log.read_bytes() == b"next\n"


def test_a_missing_log_is_not_rotated(tmp_path: Path) -> None:
    service.rotate_log(tmp_path / "gone.log")

    assert list(tmp_path.iterdir()) == []


def _on_homebrews_path(name: str) -> str:
    """Find every program in Homebrew's folder, as ``shutil.which`` would there."""
    return f"/opt/homebrew/bin/{name}"


def _installed_version(name: str, *, installed: dict[str, str]) -> str:
    """Answer as ``importlib.metadata.version`` would with only ``installed`` present."""
    if name not in installed:
        raise metadata.PackageNotFoundError(name)
    return installed[name]


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
