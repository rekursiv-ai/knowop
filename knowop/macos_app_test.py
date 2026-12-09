from __future__ import annotations

from pathlib import Path
from subprocess import Popen
from typing import TYPE_CHECKING

import contextlib
import hashlib
import os
import plistlib
import shutil
import signal
import stat
import subprocess
import sys

import pytest

from knowop import macos_app
from knowop.menubar import ICON


if TYPE_CHECKING:
    from collections.abc import Generator, Sequence


_DARWIN = sys.platform == "darwin"


def _codesign(argv: Sequence[str]) -> tuple[int, str]:
    """Run ``argv``, as knowop's own runner does."""
    done = subprocess.run(  # noqa: S603 -- codesign, on a folder this test wrote.
        argv,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, done.stdout + done.stderr


def _sign(argv: Sequence[str]) -> tuple[int, str]:
    """Run sips and codesign on macOS; elsewhere, where there are none, do nothing."""
    if _DARWIN:
        return _codesign(argv)
    assert argv[0] in {"sips", "codesign"}, argv
    return 0, ""


@pytest.fixture(scope="module")
def app(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one app for this module: the copy and the signature take a while."""
    built = tmp_path_factory.mktemp("app") / "KnowOp.app"
    macos_app.install(built, _sign)
    return built


@pytest.fixture
def stub_python(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Make this Python a shell stub that starts as the real one does.

    The real executable is 32 MB, which each install hashes and copies. Traced
    (``strace -e trace=process,file``), a probe of an app built from it opens
    ``Contents/pyvenv.cfg`` and stats the library under the ``home`` it names;
    it exits 1 when either is missing. The stub does the same, in a prefix
    seeded with only ``lib/pythonX.Y/encodings``.

    Returns:
      executable: The stub, where install looks for this Python.

    """
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    prefix = tmp_path_factory.mktemp("prefix")
    (prefix / "lib" / f"python{version}" / "encodings").mkdir(parents=True)
    executable = prefix / "bin" / f"python{version}"
    executable.parent.mkdir()
    executable.write_text(
        "#!/bin/sh\n"
        "while IFS= read -r line; do\n"
        '    case $line in "home = "*) home=${line#home = } ;; esac\n'
        'done < "${0%/*}/../pyvenv.cfg" || exit 1\n'
        f'[ -d "$home/../lib/python{version}/encodings" ]\n',
    )
    executable.chmod(0o755)
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    return executable


def test_the_app_is_known_as_knowop_and_built_for_this_python(
    tmp_path: Path,
    stub_python: Path,
) -> None:
    """Settings lists the app by name and icon; a new Python is a new build."""
    macos_app.install(tmp_path / "KnowOp.app", _sign)

    build = stub_python.read_bytes() + macos_app._KEEP.encode() + ICON
    assert plistlib.loads(
        (tmp_path / "KnowOp.app" / "Contents" / "Info.plist").read_bytes(),
    ) == {
        "CFBundleDisplayName": "KnowOp",
        "CFBundleExecutable": "KnowOp",
        "CFBundleIconFile": "AppIcon",
        "CFBundleIdentifier": "ai.rekursiv.knowop",
        "CFBundleName": "KnowOp",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": (
            f"{sys.version_info.major}.{sys.version_info.minor}"
        ),
        "KnowOpBuild": hashlib.sha256(build).hexdigest(),
        "LSUIElement": True,
    }


def test_the_app_holds_a_copy_of_this_python_its_runner_and_their_config(
    tmp_path: Path,
    stub_python: Path,
) -> None:
    macos_app.install(tmp_path / "KnowOp.app", _sign)

    contents = tmp_path / "KnowOp.app" / "Contents"
    executable = contents / "MacOS" / "KnowOp"
    assert executable.read_bytes() == stub_python.read_bytes()
    assert stat.S_IMODE(executable.stat().st_mode) == 0o755
    resources = contents / "Resources"
    # The icon is drawn by sips, which only macOS has.
    assert {p.name for p in resources.iterdir()} - {"AppIcon.icns"} == {
        "keep.py",
        "pyvenv.cfg",
    }
    assert (resources / "keep.py").read_text() == macos_app._KEEP
    assert (resources / "pyvenv.cfg").read_text() == f"home = {stub_python.parent}\n"
    assert (contents / "pyvenv.cfg").readlink() == Path("Resources/pyvenv.cfg")


@pytest.mark.skipif(not _DARWIN, reason="macOS's sips")
def test_the_app_shows_the_knowop_icon(app: Path) -> None:
    """Settings lists the app by name and icon, as in Screen Recording."""
    icon = app / "Contents" / "Resources" / "AppIcon.icns"
    assert icon.read_bytes()[:4] == b"icns"


@pytest.mark.usefixtures("stub_python")
def test_an_app_sips_cannot_draw_an_icon_for_is_built_without_one(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def refuse_sips(argv: Sequence[str]) -> tuple[int, str]:
        return (1, "no SVG") if argv[0] == "sips" else _sign(argv)

    macos_app.install(tmp_path / "KnowOp.app", refuse_sips)

    assert (tmp_path / "KnowOp.app" / "Contents" / "Info.plist").is_file()
    assert caplog.messages == ["KnowOp.app without its icon: sips said no SVG"]


@pytest.mark.skipif(not _DARWIN, reason="macOS's codesign")
def test_macos_verifies_the_app(app: Path) -> None:
    assert _codesign(["codesign", "--verify", "--strict", str(app)]) == (0, "")


@pytest.mark.usefixtures("stub_python")
def test_codesign_signs_the_staged_app_as_knowop(tmp_path: Path) -> None:
    signed: list[list[str]] = []

    def record(argv: Sequence[str]) -> tuple[int, str]:
        signed.append(list(argv))
        return _sign(argv)

    macos_app.install(tmp_path / "KnowOp.app", record)

    resources = tmp_path / ".staged-KnowOp.app" / "Contents" / "Resources"
    assert signed == [
        [
            "sips",
            "-s",
            "format",
            "icns",
            "-z",
            "512",
            "512",
            str(resources / "AppIcon.svg"),
            "--out",
            str(resources / "AppIcon.icns"),
        ],
        [
            "codesign",
            "--force",
            "--sign",
            "-",
            "--identifier",
            "ai.rekursiv.knowop",
            str(tmp_path / ".staged-KnowOp.app"),
        ],
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["KnowOp.app"]


def test_no_app_is_built_without_this_pythons_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A Python with no ``bin/pythonX.Y`` has nothing to copy; the launcher runs bare."""
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "gone"))

    macos_app.install(tmp_path / "KnowOp.app", _sign)

    assert not (tmp_path / "KnowOp.app").exists()
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    python = tmp_path / "gone" / "bin" / f"python{version}"
    assert caplog.messages == [f"no KnowOp.app: {python} is not a file"]


def test_a_built_app_starts(app: Path) -> None:
    assert _codesign(macos_app.probe(app)) == (0, "")


def test_the_probe_starts_the_apps_python_as_its_command_does(tmp_path: Path) -> None:
    """A probe run any other way vouches for a start the launcher never makes."""
    app = tmp_path / "KnowOp.app"

    assert macos_app.probe(app) == [*macos_app.command(app)[:-1], "-c", ""]


def test_the_app_runs_a_command_with_its_arguments_and_exit_code(app: Path) -> None:
    code, out = _codesign(
        [*macos_app.command(app), "/bin/sh", "-c", 'echo "[$1]"; exit 7', "-", "a b"],
    )

    assert (code, out) == (7, "[a b]\n")


def test_the_app_gives_a_signal_to_its_command_and_exits_as_it_did(app: Path) -> None:
    with _started([*macos_app.command(app), "/bin/sh", "-c", _TRAPPED]) as kept:
        assert kept.stdout is not None
        assert kept.stdout.readline() == "up\n"
        kept.send_signal(signal.SIGTERM)

        assert kept.wait(timeout=5) == 9


def test_a_signal_before_the_app_has_its_commands_pid_is_given_to_it(
    app: Path,
    tmp_path: Path,
) -> None:
    """A signal between the command's start and ``posix_spawn``'s return still arrives.

    ``held.py`` runs the app's ``keep.py`` with ``os.posix_spawn`` returning only
    once stdin closes, so the signal lands in that window every time.
    """
    held = tmp_path / "held.py"
    held.write_text(
        "import os\n"
        "import runpy\n"
        "import sys\n"
        "\n"
        "spawn = os.posix_spawn\n"
        "\n"
        "\n"
        "def held(*args, **kwargs):\n"
        "    child = spawn(*args, **kwargs)\n"
        "    sys.stdin.read()\n"
        "    return child\n"
        "\n"
        "\n"
        "os.posix_spawn = held\n"
        "sys.argv = sys.argv[1:]\n"
        'runpy.run_path(sys.argv[0], run_name="__main__")\n',
    )
    executable, *flags, keep = macos_app.command(app)
    with _started(
        [executable, *flags, str(held), keep, "/bin/sh", "-c", _TRAPPED],
        stdin=subprocess.PIPE,
    ) as kept:
        assert kept.stdin is not None
        assert kept.stdout is not None
        assert kept.stdout.readline() == "up\n"
        kept.send_signal(signal.SIGTERM)
        kept.stdin.close()

        assert kept.wait(timeout=5) == 9


def test_the_apps_command_starts_with_the_signal_mask_the_app_started_with(
    app: Path,
) -> None:
    """The command's mask is the app's from before it held the signals it passes on."""
    probe = (
        "import signal; print(*map(int, signal.pthread_sigmask(signal.SIG_BLOCK, ())))"
    )
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    try:
        code, out = _codesign(
            [*macos_app.command(app), sys.executable, "-I", "-S", "-c", probe],
        )
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)

    assert (code, sorted(map(int, out.split()))) == (
        0,
        sorted(map(int, before | {signal.SIGUSR1})),
    )


def test_a_command_a_signal_killed_exits_as_a_shell_says(app: Path) -> None:
    code, _ = _codesign([*macos_app.command(app), "/bin/sh", "-c", "kill -9 $$"])

    assert code == 128 + signal.SIGKILL


def test_the_same_python_keeps_the_app_it_built(app: Path) -> None:
    executable = app / "Contents" / "MacOS" / "KnowOp"
    before = executable.stat().st_ino

    macos_app.install(app, _sign)

    assert executable.stat().st_ino == before


@pytest.mark.usefixtures("stub_python")
def test_a_stale_app_is_replaced_whole(tmp_path: Path) -> None:
    stale = tmp_path / "KnowOp.app"
    macos_app.install(stale, _sign)
    (stale / "Contents" / "Info.plist").write_bytes(b"old")
    (stale / "Contents" / "Resources" / "left-behind").write_text("old")

    macos_app.install(stale, _sign)

    assert not (stale / "Contents" / "Resources" / "left-behind").exists()
    assert _codesign(macos_app.probe(stale)) == (0, "")


@pytest.mark.usefixtures("stub_python")
def test_an_app_codesign_refused_is_not_installed(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def refuse(argv: Sequence[str]) -> tuple[int, str]:
        return (1, "no\n") if argv[0] == "codesign" else _sign(argv)

    macos_app.install(tmp_path / "KnowOp.app", refuse)

    assert list(tmp_path.iterdir()) == []
    assert caplog.messages == ["no KnowOp.app: codesign said no"]


@pytest.mark.usefixtures("stub_python")
def test_a_refusal_that_took_the_staged_app_with_it_installs_nothing(
    tmp_path: Path,
) -> None:
    """Cleaning up after a refusal never fails the install over what is gone."""

    def refuse(argv: Sequence[str]) -> tuple[int, str]:
        if argv[0] != "codesign":
            return _sign(argv)
        shutil.rmtree(argv[-1])
        return 1, "no"

    macos_app.install(tmp_path / "KnowOp.app", refuse)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not _DARWIN, reason="macOS's codesign")
def test_macos_verifies_a_replaced_app(app: Path, tmp_path: Path) -> None:
    stale = tmp_path / "KnowOp.app"
    shutil.copytree(app, stale, symlinks=True)
    (stale / "Contents" / "Info.plist").write_bytes(b"old")

    macos_app.install(stale, _codesign)

    assert _codesign(["codesign", "--verify", "--strict", str(stale)]) == (0, "")


_TRAPPED = 'trap "exit 9" TERM; echo up; sleep 30 & wait'
"""A command that says it is up, then exits 9 on SIGTERM."""


@contextlib.contextmanager
def _started(argv: Sequence[str], stdin: int | None = None) -> Generator[Popen[str]]:
    """Start ``argv`` in a session of its own, killed whole however the test ends."""
    with Popen(  # noqa: S603 -- the app just built, fixed words.
        argv,
        stdin=stdin,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as started:
        try:
            yield started
        finally:
            # Popen's exit waits for an app still waiting on its command, past the
            # test's timeout; the command's ``sleep`` outlives even an app that exited.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(started.pid, signal.SIGKILL)


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
