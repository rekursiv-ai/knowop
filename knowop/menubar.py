# ruff: noqa: N802 -- The Protocols below mirror AppKit's selector names.
"""Show knowop in the macOS menu bar: whether this computer is connected, and where.

On macOS, ``knowop connect`` at a terminal starts ``knowop menubar`` beside its connect
services, as a launchd agent of its own (:mod:`service`). It shows the knowop mark for
as long as it runs, and a menu: whether this computer is connected, after a green or
red dot; each server a connect service here serves, with the account, its hosts and
their live sessions as ``knowop status`` shows them, and a line that opens the
server's web app; then Quit KnowOp, there from the start. A line that opens nothing
reads as plainly as one that does, never dimmed. Every 10 s it reads ``knowop status
--json --here`` from a process of its own, so a slow server never holds the menu bar
and a knowop upgraded since gives the next answer. Quit stops this computer's connect
services, then itself, until the next login or ``knowop connect``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, NotRequired, Protocol, TypedDict, cast
from urllib import parse

import functools
import importlib
import subprocess
import sys
import threading

from trackinizer.client.errors import ClientError
from treekle import json_loads
from wrapt import lazy_import


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


# macOS alone has them: importing them eagerly would make this module, and so its pure
# half, unimportable on Linux. Each is resolved at its first use.
_appkit = lazy_import("AppKit")
_helper = lazy_import("PyObjCTools.AppHelper")


__all__ = ["ICON", "Line", "Report", "problem", "run", "set_icon", "status", "view"]


_MARK: Final = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <g fill="none" stroke="#000" stroke-width="8" stroke-linecap="square"
     stroke-linejoin="round">
    <path d="M9 10V54"/>
    <path d="M29 12 9 32 29 52H35a20 20 0 0 0 0-40Z"/>
  </g>
</svg>"""
"""The knowop mark, as the web app's favicon draws it, in black: a template image."""

ICON: Final = b"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="#0b0c0e"/>
  <g fill="none" stroke="#f7f8f8" stroke-width="6.5" stroke-linecap="square"
     stroke-linejoin="round" transform="translate(12.8 12.8) scale(0.6)">
    <path d="M9 10V54"/>
    <path d="M29 12 9 32 29 52H35a20 20 0 0 0 0-40Z"/>
  </g>
</svg>"""
"""The knowop icon, as the web app's draws it: the mark, light, on a dark square."""

_ACCESSORY: Final = 1
"""``NSApplicationActivationPolicyAccessory``: a menu bar item, no Dock icon."""

_VARIABLE_LENGTH: Final = -1.0
"""``NSVariableStatusItemLength``: as wide as the mark."""

_INSET: Final = 14.0
"""Points from a menu's edge to its items' text: a label view's text starts there too."""

_PAD: Final = 3.0
"""Points above and below a label view's text, as an item's own row has."""


class _Host(TypedDict):
    name: str
    status: str
    runs: list[object]


class _Login(TypedDict):
    server: str
    account: str | None
    hosts: list[_Host] | None
    problem: NotRequired[str]
    """Why the server could not be read; left out once it was."""


class _Service(TypedDict):
    name: str
    server: str
    disabled: NotRequired[bool]
    """``service.Connect``'s, left out at its default, ``False``."""


class Report(TypedDict):
    """The part of ``knowop status --json`` the menu shows."""

    logins: list[_Login]
    services: list[_Service]


@dataclass(frozen=True, slots=True, kw_only=True)
class Line:
    """One line of the menu: what it says, how, and the page it opens.

    Attributes:
      title: Its text; empty for a separator.
      url: The page it opens; empty for a line that only says something.
      kind: How it reads: plain text, a section's heading, or this computer's state,
        which a green or red dot leads.

    """

    title: str
    url: str = ""
    kind: Literal["text", "header", "connected", "disconnected"] = "text"


def view(report: Report | str) -> list[Line]:
    """Return the menu's lines above Quit.

    Args:
      report: ``knowop status --json``; else why there is none, as before a login.

    Returns:
      lines: Whether this computer is connected: every connect service here that is
        on serves a host its server shows online, and there is one. Then each server
        a service here serves: its account, its hosts with their state and live
        sessions, and a line that opens it. A login with no service here is no
        connection, and is left out.

    """
    if isinstance(report, str):
        return [Line(title="Not Connected", kind="disconnected"), Line(title=report)]
    online = {
        (login["server"], host["name"])
        for login in report["logins"]
        for host in login["hosts"] or []
        if host["status"] == "online"
    }
    served = {
        (s["server"], s["name"])
        for s in report["services"]
        if s.get("disabled") is not True
    }
    if not served:
        return [
            Line(title="Not Connected", kind="disconnected"),
            Line(title="Run knowop connect to connect this Mac"),
        ]
    lines: list[Line] = [
        Line(title="Connected", kind="connected")
        if served <= online
        else Line(title="Not Connected", kind="disconnected"),
    ]
    for login in report["logins"]:
        if login["server"] not in {server for server, _ in served}:
            continue
        server = parse.urlsplit(login["server"]).netloc
        lines += [
            Line(title=""),
            Line(title=server, kind="header"),
            *_login_lines(login, served=served),
            Line(title=f"Open {server}", url=login["server"]),
        ]
    return lines


# Kept in the file's extended attributes, as Finder keeps a custom icon.
def set_icon(path: Path) -> None:
    """Give the file ``path`` the knowop icon, which Finder and Login Items show."""
    kit = cast("_AppKit", _appkit)
    icon = kit.NSImage.alloc().initWithData_(
        kit.NSData.dataWithBytes_length_(ICON, len(ICON)),
    )
    kit.NSWorkspace.sharedWorkspace().setIcon_forFile_options_(icon, str(path), 0)


# Imported, not looked up: a PyObjC install that is there but broken fails the same way.
def problem() -> str | None:
    """Return why the menu bar cannot start in this Python; ``None`` when it can.

    Returns:
      problem: What importing AppKit raised here, as in a checkout whose environment
        predates PyObjC; ``None`` where it imports.

    """
    try:
        importlib.import_module("AppKit")
    except ImportError as error:
        return str(error)
    return None


# Never raises: a refresh that raised would schedule none after it, and the menu would
# go on showing its last answer.
def status() -> Report | str:
    """Return what ``knowop status --json --here`` prints, from this knowop.

    ``--here``: a login no connect service here serves is left unread, so its server,
    stopped or wedged, never holds the menu past the timeout below.

    Returns:
      report: The report; else why it printed none, as before a login, or why it
        did not finish.

    """
    try:
        done = subprocess.run(  # noqa: S603 -- this interpreter running this package, fixed words.
            # ``knowop`` once exported; the package that holds this module, in any form.
            # ``-P``: a launcher starts this at home, which ``-m`` would put on the path.
            [
                sys.executable,
                "-P",
                "-m",
                __name__.rpartition(".")[0],
                "status",
                "--json",
                "--here",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return f"knowop status took over {error.timeout:g} s"
    except OSError as error:
        return str(error)
    # A login the server refused exits 1 after the report, which still says so.
    try:
        return json_loads(done.stdout, Report)
    except ValueError:
        said = done.stderr.strip().splitlines()
        return (
            said[-1].removeprefix("knowop: ")
            if said
            else "knowop status printed no report"
        )


# Each refresh asks in a thread of its own and shows its answer on the main thread,
# which alone may touch AppKit.
def run(
    *,
    stop: Callable[[], None],
    report: Callable[[], Report | str] = status,
    every: float = 10.0,
    spawn: Callable[[Callable[[], None]], None] = lambda work: threading.Thread(
        target=work,
        daemon=True,
    ).start(),
) -> None:
    """Show knowop's status item, refreshed every ``every`` s, until Quit.

    Args:
      stop: Stops this computer's connect services; Quit runs it, then ends this.
      report: Answers each refresh, off the main thread.
      every: Seconds from one answer shown to the next refresh.
      spawn: Runs a refresh off the main thread.

    """
    kit = cast("_AppKit", _appkit)
    helper = cast("_AppHelper", _helper)
    app = kit.NSApplication.sharedApplication()
    app.setActivationPolicy_(_ACCESSORY)
    item = kit.NSStatusBar.systemStatusBar().statusItemWithLength_(_VARIABLE_LENGTH)
    mark = kit.NSImage.alloc().initWithData_(
        kit.NSData.dataWithBytes_length_(_MARK, len(_MARK)),
    )
    mark.setSize_((18.0, 18.0))
    mark.setTemplate_(True)
    item.button().setImage_(mark)
    menu = kit.NSMenu.alloc().init()
    item.setMenu_(menu)
    bar = _Bar(button=item.button(), menu=menu, target=_target(stop))

    def answer(said: Report | str) -> None:
        bar.show(view(said))
        helper.callLater(every, refresh)

    def refresh() -> None:
        spawn(lambda: helper.callAfter(answer, report()))

    bar.show([Line(title="Checking…")])
    refresh()
    helper.runEventLoop()


def _login_lines(login: _Login, *, served: set[tuple[str, str]]) -> list[Line]:
    """Return what the menu says of ``login`` between its server and its Open line."""
    if "problem" in login:
        return [Line(title=f"Unavailable: {login['problem']}")]
    if login["account"] is None:
        return [Line(title="Signed out: run knowop login")]
    lines = [Line(title=login["account"])]
    for host in login["hosts"] or []:
        count = len(host["runs"])
        runs = f", {count} run{'' if count == 1 else 's'} live" if count else ""
        here = " (This Mac)" if (login["server"], host["name"]) in served else ""
        lines.append(Line(title=f"{host['name']}{here}: {host['status']}{runs}"))
    return lines


@dataclass(frozen=True, slots=True, kw_only=True)
class _Bar:
    """The status item's button and menu, and the one target of the menu's lines."""

    button: _Button
    menu: _Menu
    target: _Target

    def show(self, lines: list[Line]) -> None:
        """Make the menu ``lines``, then Quit KnowOp; the first line is the tooltip.

        Args:
          lines: What the menu says above Quit, its heading first.

        """
        kit = cast("_AppKit", _appkit)
        self.button.setToolTip_(f"KnowOp: {lines[0].title}")
        self.menu.removeAllItems()
        for line in lines:
            self.menu.addItem_(_menu_item(line, self.target))
        self.menu.addItem_(kit.NSMenuItem.separatorItem())
        leave = kit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Quit KnowOp",
            "quit:",
            "q",
        )
        leave.setTarget_(self.target)
        self.menu.addItem_(leave)


def _menu_item(line: Line, target: _Target) -> _MenuItem:
    """Return ``line`` as a menu item: a separator, a page it opens, or text alone."""
    kit = cast("_AppKit", _appkit)
    if not line.title:
        return kit.NSMenuItem.separatorItem()
    if line.url:
        item = kit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            line.title,
            "open:",
            "",
        )
        item.setTarget_(target)
        item.setRepresentedObject_(line.url)
        return item
    # Not clickable, yet read as plainly as one: AppKit dims a disabled item's title,
    # even a styled one (measured on macOS 27), but not a view an item holds.
    label = kit.NSTextField.labelWithAttributedString_(_styled(line))
    width, height = label.fittingSize()
    holder = kit.NSView.alloc().initWithFrame_(
        ((0.0, 0.0), (width + 2 * _INSET, height + 2 * _PAD)),
    )
    label.setFrameOrigin_((_INSET, _PAD))
    holder.addSubview_(label)
    item = kit.NSMenuItem.alloc().init()
    item.setView_(holder)
    return item


def _styled(line: Line) -> _Text:
    """Return ``line``'s title in the menu's font and the label's color, a dot first."""
    kit = cast("_AppKit", _appkit)
    font = kit.NSFont.menuFontOfSize_(0)
    if line.kind == "header":
        font = kit.NSFont.boldSystemFontOfSize_(font.pointSize())
    dots = {
        "connected": kit.NSColor.systemGreenColor,
        "disconnected": kit.NSColor.systemRedColor,
    }
    text = kit.NSMutableAttributedString.alloc().init()
    for words, color in (
        *([("● ", dots[line.kind]())] if line.kind in dots else []),
        (line.title, kit.NSColor.labelColor()),
    ):
        text.appendAttributedString_(
            kit.NSAttributedString.alloc().initWithString_attributes_(
                words,
                {"NSColor": color, "NSFont": font},
            ),
        )
    return text


# A menu item holds its target weakly. A plain Python object reaches AppKit through a
# proxy that the run loop's autorelease pool releases, and AppKit then disabled each
# line aimed at it, Quit included. An NSObject subclass is itself the Objective-C object,
# alive while Python holds it.
def _target(stop: Callable[[], None]) -> _Target:
    """Return the target of the menu's ``open:`` and ``quit:`` lines; Quit runs ``stop``."""
    target = _target_class(cast("_AppKit", _appkit).NSObject).alloc().init()
    target.stop = stop
    return target


# Made once: Objective-C allows one class of a name in a process.
@functools.cache
def _target_class(base: type) -> _Targets:
    """Return the class of the menu's target, an NSObject subclass made at first use."""
    # PyObjC hands AppKit's ``open:`` and ``quit:`` to the methods ``open_``, ``quit_``.
    methods = {"open_": _open, "quit_": _quit}
    # By the base's metaclass, PyObjC's, as a class statement would make it.
    return cast("_Targets", type(base)("KnowOpMenuTarget", (base,), methods))


def _open(target: _Target, sender: _MenuItem) -> None:
    """Open the page ``sender`` names."""
    del target
    kit = cast("_AppKit", _appkit)
    url = kit.NSURL.URLWithString_(sender.representedObject())
    kit.NSWorkspace.sharedWorkspace().openURL_(url)


# Quit always ends the menu bar, whose mark says it runs; a service it could not stop
# goes on in ``knowop status``, and its reason in this agent's log.
def _quit(target: _Target, sender: _MenuItem) -> None:
    """Stop this computer's connect services, then end the menu bar."""
    try:
        target.stop()
    except ClientError as error:
        sys.stderr.write(f"knowop menubar: {error}\n")
    cast("_AppKit", _appkit).NSApplication.sharedApplication().terminate_(sender)


class _Image(Protocol):
    def setSize_(self, size: tuple[float, float]) -> None: ...
    def setTemplate_(self, template: bool) -> None: ...


class _Button(Protocol):
    def setImage_(self, image: _Image) -> None: ...
    def setToolTip_(self, tip: str) -> None: ...


class _MenuItem(Protocol):
    def setTarget_(self, target: object) -> None: ...
    def setRepresentedObject_(self, value: str) -> None: ...
    def representedObject(self) -> str: ...
    def setView_(self, view: _View) -> None: ...


class _View(Protocol):
    def addSubview_(self, view: _Label) -> None: ...


class _Views(Protocol):
    def alloc(self) -> _NewView: ...


class _NewView(Protocol):
    def initWithFrame_(
        self,
        frame: tuple[tuple[float, float], tuple[float, float]],
    ) -> _View: ...


class _Label(Protocol):
    def fittingSize(self) -> tuple[float, float]: ...
    def setFrameOrigin_(self, origin: tuple[float, float]) -> None: ...


class _Labels(Protocol):
    def labelWithAttributedString_(self, text: _Text) -> _Label: ...


class _Font(Protocol):
    def pointSize(self) -> float: ...


class _Fonts(Protocol):
    def menuFontOfSize_(self, size: float) -> _Font: ...
    def boldSystemFontOfSize_(self, size: float) -> _Font: ...


class _Colors(Protocol):
    def labelColor(self) -> object: ...
    def systemGreenColor(self) -> object: ...
    def systemRedColor(self) -> object: ...


class _Text(Protocol):
    def appendAttributedString_(self, run: object) -> None: ...


class _NewText(Protocol):
    def init(self) -> _Text: ...


class _Texts(Protocol):
    def alloc(self) -> _NewText: ...


class _NewRun(Protocol):
    def initWithString_attributes_(
        self,
        words: str,
        attributes: dict[str, object],
    ) -> object: ...


class _Runs(Protocol):
    def alloc(self) -> _NewRun: ...


class _Menu(Protocol):
    def removeAllItems(self) -> None: ...
    def addItem_(self, item: _MenuItem) -> None: ...


class _StatusItem(Protocol):
    def button(self) -> _Button: ...
    def setMenu_(self, menu: _Menu) -> None: ...


class _StatusBar(Protocol):
    def statusItemWithLength_(self, length: float) -> _StatusItem: ...


class _StatusBars(Protocol):
    def systemStatusBar(self) -> _StatusBar: ...


class _Application(Protocol):
    def setActivationPolicy_(self, policy: int) -> bool: ...
    def terminate_(self, sender: object) -> None: ...


class _Applications(Protocol):
    def sharedApplication(self) -> _Application: ...


class _Target(Protocol):
    """The menu's target: its ``quit:`` runs ``stop``."""

    stop: Callable[[], None]


class _NewTarget(Protocol):
    def init(self) -> _Target: ...


class _Targets(Protocol):
    def alloc(self) -> _NewTarget: ...


class _NewImage(Protocol):
    def initWithData_(self, data: object) -> _Image: ...


class _Images(Protocol):
    def alloc(self) -> _NewImage: ...


class _Data(Protocol):
    def dataWithBytes_length_(self, data: bytes, length: int) -> object: ...


class _NewMenu(Protocol):
    def init(self) -> _Menu: ...


class _Menus(Protocol):
    def alloc(self) -> _NewMenu: ...


class _NewMenuItem(Protocol):
    def init(self) -> _MenuItem: ...
    def initWithTitle_action_keyEquivalent_(
        self,
        title: str,
        action: str | None,
        key: str,
    ) -> _MenuItem: ...


class _MenuItems(Protocol):
    def alloc(self) -> _NewMenuItem: ...
    def separatorItem(self) -> _MenuItem: ...


class _URLs(Protocol):
    def URLWithString_(self, text: str) -> object: ...


class _Workspace(Protocol):
    def openURL_(self, url: object) -> bool: ...
    def setIcon_forFile_options_(
        self,
        image: _Image,
        path: str,
        options: int,
    ) -> bool: ...


class _Workspaces(Protocol):
    def sharedWorkspace(self) -> _Workspace: ...


class _AppKit(Protocol):
    """The part of PyObjC's ``AppKit`` this module calls, which ships no types."""

    NSApplication: _Applications
    NSAttributedString: _Runs
    NSColor: _Colors
    NSData: _Data
    NSFont: _Fonts
    NSImage: _Images
    NSMenu: _Menus
    NSMenuItem: _MenuItems
    NSMutableAttributedString: _Texts
    NSObject: type
    NSStatusBar: _StatusBars
    NSTextField: _Labels
    NSURL: _URLs
    NSView: _Views
    NSWorkspace: _Workspaces


class _AppHelper(Protocol):
    """The part of PyObjC's ``PyObjCTools.AppHelper`` this module calls."""

    def callAfter(
        self,
        call: Callable[[Report | str], None],
        answer: Report | str,
        /,
    ) -> None: ...
    def callLater(self, delay: float, call: Callable[[], None], /) -> None: ...
    def runEventLoop(self) -> None: ...
