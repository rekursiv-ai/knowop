"""Run knowop's launchd agents under KnowOp.app, so macOS asks in KnowOp's name.

macOS asks a person about their Desktop, Photos or Music in the name of the
*responsible* process: the one launchd started, whichever descendant touched them. A
connect agent's was a bare interpreter, so the dialogs said ``python3.14`` for what an
agent's shell did, and each new Python, a new hash to macOS, asked all over again.

The responsible process has to be the bundle's executable, and stay it: launchd follows
the process it started, and an ``exec`` of knowop's interpreter from there would make
that the interpreter again. So the executable is a copy of an interpreter that runs
:data:`_KEEP`, which starts the command it is given, passes on what launchd signals and
exits as it did. The command itself runs as it always has, under its own interpreter.
No compiler is needed: ``codesign``, which every Mac has, signs the copy ad hoc. The
app carries the knowop icon, which those dialogs and System Settings show beside its
name.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import hashlib
import logging
import plistlib
import shutil
import sys

from knowop.menubar import ICON


if TYPE_CHECKING:
    from trackinizer.lib.posix import systemd


__all__ = ["command", "install", "probe"]


_logger: Final = logging.getLogger(__name__)

_IDENTIFIER: Final = "ai.rekursiv.knowop"
"""What macOS knows the app by; the settings it keeps are under this."""

_KEEP: Final = """\
import os
import signal
import sys

passed = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)


def forward(number, _frame):
    os.kill(child, number)


# Held until ``child`` is set: one that came before would find no command to go to.
mask = signal.pthread_sigmask(signal.SIG_BLOCK, passed)
for number in passed:
    signal.signal(number, forward)
child = os.posix_spawn(sys.argv[1], sys.argv[1:], os.environ, setsigmask=mask)
signal.pthread_sigmask(signal.SIG_SETMASK, mask)
code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
sys.exit(128 - code if code < 0 else code)
"""
"""What the app runs: launchd restarts on an exit code, so it keeps the command's."""


def probe(app: Path) -> list[str]:
    """Return a command that succeeds when ``app`` can start.

    Args:
      app: The ``.app`` folder.

    Returns:
      argv: It fails for an app never installed, or whose Python has since gone.

    """
    return [str(app / "Contents" / "MacOS" / "KnowOp"), "-I", "-S", "-c", ""]


def command(app: Path) -> list[str]:
    """Return the command that runs what follows it under ``app``.

    Args:
      app: The ``.app`` folder.

    Returns:
      argv: To be followed by an absolute path and its arguments.

    """
    return [
        str(app / "Contents" / "MacOS" / "KnowOp"),
        "-I",
        "-S",
        str(app / "Contents" / "Resources" / "keep.py"),
    ]


# Rebuilt only for a new Python: the same bytes keep what the person answered macOS.
# Failure costs the name alone: the launcher runs knowop directly when the app won't.
def install(app: Path, run: systemd.Run) -> None:
    """Build ``app`` from this Python, unless it is built already.

    Args:
      app: The ``.app`` folder to write.
      run: Runs ``codesign``.

    """
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    python = Path(sys.base_prefix) / "bin" / f"python{version}"
    if not python.is_file():
        _logger.warning("no KnowOp.app: %s is not a file", python)
        return
    with python.open("rb") as stream:
        build = hashlib.file_digest(
            stream,
            "sha256",  # pragma: no mutate[case-insensitive] -- Hash names ignore case.
        )
    build.update(_KEEP.encode() + ICON)
    info = plistlib.dumps(
        {
            "CFBundleDisplayName": "KnowOp",
            "CFBundleExecutable": "KnowOp",
            "CFBundleIconFile": "AppIcon",
            "CFBundleIdentifier": _IDENTIFIER,
            "CFBundleName": "KnowOp",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": version,
            "KnowOpBuild": build.hexdigest(),
            "LSUIElement": True,
        },
    )
    written = app / "Contents" / "Info.plist"
    if written.is_file() and written.read_bytes() == info:
        return
    staged = app.with_name(f".staged-{app.name}")
    shutil.rmtree(staged, ignore_errors=True)
    resources = staged / "Contents" / "Resources"
    executable = staged / "Contents" / "MacOS" / "KnowOp"
    resources.mkdir(parents=True)
    executable.parent.mkdir()
    # ``copyfile``: extended attributes would make ``codesign`` refuse the copy.
    shutil.copyfile(python, executable)
    executable.chmod(0o755)
    (staged / "Contents" / "Info.plist").write_bytes(info)
    (resources / "keep.py").write_text(_KEEP)
    # A symlink: Python reads the file beside the folder of its executable, where
    # ``codesign`` refuses a plain file, and this one points its copy at the library.
    (resources / "pyvenv.cfg").write_text(f"home = {python.parent}\n")
    (staged / "Contents" / "pyvenv.cfg").symlink_to("Resources/pyvenv.cfg")
    # ``sips``, which every Mac has, draws the SVG at each size an icon file holds.
    drawing = resources / "AppIcon.svg"
    drawing.write_bytes(ICON)
    code, out = run(
        [
            "sips",
            "-s",
            "format",
            "icns",
            "-z",
            "512",
            "512",
            str(drawing),
            "--out",
            str(resources / "AppIcon.icns"),
        ],
    )
    drawing.unlink()
    if code != 0:
        _logger.warning("KnowOp.app without its icon: sips said %s", out.strip())
    code, out = run(
        [
            "codesign",
            "--force",
            "--sign",
            "-",
            "--identifier",
            _IDENTIFIER,
            str(staged),
        ],
    )
    if code != 0:
        _logger.warning("no KnowOp.app: codesign said %s", out.strip())
        shutil.rmtree(staged, ignore_errors=True)
        return
    shutil.rmtree(app, ignore_errors=True)
    staged.replace(app)
