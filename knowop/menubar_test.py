"""The menu bar's view of ``knowop status --json``, and its status item over fake AppKit."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Final, Protocol, Self, cast

import subprocess
import sys

from trackinizer.client.errors import ClientError
from treekle import json_dumps

import pytest

from knowop import menubar
from knowop.menubar import Line, Report, view


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path


_ALPHA: Final = "https://alpha.knowop.ai"
_LAB: Final = "http://127.0.0.1:8802"


def _report(*, lab: str = "online", lab_service: bool = True) -> Report:
    """Return a status of two logins, each with a host this computer serves."""
    return {
        "logins": [
            {
                "server": _ALPHA,
                "account": "ada@example.com",
                "hosts": [
                    {"name": "ada-mac", "status": "online", "runs": [{}, {}]},
                    {"name": "gpu1", "status": "offline", "runs": [{}]},
                ],
            },
            {
                "server": _LAB,
                "account": "ada@example.com",
                "hosts": [{"name": "lab-mac", "status": lab, "runs": []}],
            },
        ],
        "services": [
            {"name": "ada-mac", "server": _ALPHA, "disabled": False},
            {"name": "lab-mac", "server": _LAB, "disabled": not lab_service},
        ],
    }


def test_the_menu_shows_each_server_its_account_hosts_and_a_line_opening_it() -> None:
    assert view(_report()) == [
        Line(title="KnowOp: Connected"),
        Line(title=""),
        Line(title="alpha.knowop.ai"),
        Line(title="ada@example.com"),
        Line(title="ada-mac (This Mac): online, 2 runs live"),
        Line(title="gpu1: offline, 1 run live"),
        Line(title="Open alpha.knowop.ai", url=_ALPHA),
        Line(title=""),
        Line(title="127.0.0.1:8802"),
        Line(title="ada@example.com"),
        Line(title="lab-mac (This Mac): online"),
        Line(title="Open 127.0.0.1:8802", url=_LAB),
    ]


@pytest.mark.parametrize(
    ("lab", "lab_service", "connected"),
    [("offline", True, False), ("never", True, False), ("offline", False, True)],
    ids=["a service's host offline", "never online", "that service turned off"],
)
def test_this_computer_reads_connected_while_every_service_on_serves_online(
    lab: str,
    lab_service: bool,
    connected: bool,
) -> None:
    heading = view(_report(lab=lab, lab_service=lab_service))[0]

    assert heading == Line(
        title=f"KnowOp: {'Connected' if connected else 'Not Connected'}",
    )


def test_no_service_here_reads_not_connected() -> None:
    report = _report()
    report["services"] = []

    assert view(report)[0] == Line(title="KnowOp: Not Connected")


def test_a_refused_login_says_to_log_in_again_and_lists_no_host() -> None:
    report = _report()
    report["logins"][1] = {"server": _LAB, "account": None, "hosts": None}

    lines = view(report)

    assert lines[0] == Line(title="KnowOp: Not Connected")
    assert lines[-3:] == [
        Line(title="127.0.0.1:8802"),
        Line(title="Signed out: run knowop login"),
        Line(title="Open 127.0.0.1:8802", url=_LAB),
    ]


def test_a_server_that_did_not_answer_says_why_and_the_others_still_show() -> None:
    report = _report(lab_service=False)
    report["logins"][1] = {
        "server": _LAB,
        "account": None,
        "hosts": None,
        "problem": "GET /api/me/profile failed: refused",
    }

    lines = view(report)

    assert lines[0] == Line(title="KnowOp: Connected")
    assert lines[-2:] == [
        Line(title="Unavailable: GET /api/me/profile failed: refused"),
        Line(title="Open 127.0.0.1:8802", url=_LAB),
    ]


def test_no_report_says_why() -> None:
    assert view("not logged in; run knowop login") == [
        Line(title="KnowOp: Not Connected"),
        Line(title="not logged in; run knowop login"),
    ]


@pytest.mark.parametrize(
    ("out", "err", "read"),
    [
        (json_dumps(_report()), "", _report()),
        (
            "",
            "knowop: not logged in; run knowop login\n",
            "not logged in; run knowop login",
        ),
        ("{}", "", "knowop status printed no report"),
    ],
    ids=["a report", "none before a login", "not a report"],
)
def test_status_reads_what_this_knowop_prints_whatever_it_exits_with(
    monkeypatch: pytest.MonkeyPatch,
    out: str,
    err: str,
    read: Report | str,
) -> None:
    asked: list[tuple[Sequence[str], dict[str, object]]] = []

    def answer(
        argv: Sequence[str],
        **options: object,
    ) -> subprocess.CompletedProcess[str]:
        asked.append((argv, options))
        return subprocess.CompletedProcess(argv, 1, stdout=out, stderr=err)

    monkeypatch.setattr(subprocess, "run", answer)

    assert menubar.status() == read
    package = menubar.__name__.rpartition(".")[0]
    assert asked == [
        (
            [sys.executable, "-P", "-m", package, "status", "--json"],
            {"capture_output": True, "text": True, "timeout": 60, "check": False},
        ),
    ]


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (subprocess.TimeoutExpired(["knowop"], 60), "knowop status took over 60 s"),
        (FileNotFoundError("no python3"), "no python3"),
    ],
    ids=["too slow", "gone"],
)
def test_status_that_cannot_finish_says_why_rather_than_raise(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    said: str,
) -> None:
    def fail(argv: object, **_: object) -> subprocess.CompletedProcess[str]:
        del argv
        raise error

    monkeypatch.setattr(subprocess, "run", fail)

    assert menubar.status() == said


def test_status_reads_a_service_written_with_its_defaults_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``knowop status --json`` leaves out each field at its default: an enabled
    # service's ``disabled``.
    report = _report()
    enabled = [{"name": s["name"], "server": s["server"]} for s in report["services"]]
    out = json_dumps({**report, "services": enabled})

    def answer(argv: Sequence[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", answer)

    assert view(menubar.status())[0] == Line(title="KnowOp: Connected")


class _ObjC(Protocol):
    """The part of PyObjC's ``objc`` the test below calls."""

    def autorelease_pool(self) -> AbstractContextManager[object]: ...


class _Aimed(Protocol):
    """A real menu item, as far as its target goes."""

    def target(self) -> object: ...


def test_a_menu_items_target_outlives_the_autorelease_pool_that_made_it() -> None:
    """A menu item holds its target weakly: Quit, aimed at a dead one, was disabled."""
    pytest.importorskip("AppKit")
    objc = cast("_ObjC", pytest.importorskip("objc"))
    target = menubar._target(lambda: None)

    with objc.autorelease_pool():
        item = menubar._menu_item(Line(title="Open x", url=_ALPHA), target)

    assert cast("_Aimed", item).target() is target


class _Item:
    # All three, as AppKit's selector takes them: no default stands in for one.
    def __init__(self, title: str, action: str | None, key: str) -> None:
        self.title, self.action, self.key = title, action, key
        self.target: object = None
        self.url = ""
        self.enabled = True

    def setTarget_(self, target: object) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.target = target

    def setRepresentedObject_(self, url: str) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.url = url

    def representedObject(self) -> str:  # noqa: N802 -- Mirrors AppKit.
        return self.url

    def setEnabled_(self, enabled: bool) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.enabled = enabled


class _Object:
    """Stands in for ``NSObject``: made with ``alloc().init()``, as PyObjC makes one."""

    @classmethod
    def alloc(cls) -> Self:
        return cls()

    def init(self) -> Self:
        return self


def _bytes(data: bytes, length: int) -> bytes:
    """Stand in for ``NSData.dataWithBytes_length_``: the bytes themselves."""
    assert length == len(data)
    return data


def _url(text: str) -> str:
    """Stand in for ``NSURL.URLWithString_``: the text, marked as a URL."""
    return f"url:{text}"


# No ``setAppearsDisabled_``: the mark stays as it is for as long as the menu bar runs.
class _Kit:
    """Stands in for AppKit: each class answers with itself, and records what it is told."""

    def __init__(self) -> None:
        self.policy = 0
        self.length = 0.0
        self.data = b""
        self.size = (0.0, 0.0)
        self.template = False
        self.image: object = None
        self.tip = ""
        self.menu: list[_Item] = []
        self.opened: list[str] = []
        self.iconed: list[tuple[object, str, int]] = []
        self.done: list[str] = []

    def namespace(self) -> SimpleNamespace:
        kit = self

        return SimpleNamespace(
            NSApplication=SimpleNamespace(sharedApplication=lambda: kit),
            NSData=SimpleNamespace(dataWithBytes_length_=_bytes),
            NSImage=SimpleNamespace(alloc=lambda: kit),
            NSMenu=SimpleNamespace(alloc=lambda: SimpleNamespace(init=lambda: kit)),
            NSMenuItem=SimpleNamespace(
                alloc=lambda: SimpleNamespace(
                    initWithTitle_action_keyEquivalent_=_Item,
                ),
                separatorItem=lambda: _Item("-", None, ""),
            ),
            NSObject=_Object,
            NSStatusBar=SimpleNamespace(systemStatusBar=lambda: kit),
            NSURL=SimpleNamespace(URLWithString_=_url),
            NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: kit),
        )

    def setActivationPolicy_(self, policy: int) -> bool:  # noqa: N802 -- Mirrors AppKit.
        self.policy = policy
        return True

    def terminate_(self, sender: object) -> None:
        assert isinstance(sender, _Item)
        self.done.append("terminate")

    def statusItemWithLength_(self, length: float) -> _Kit:  # noqa: N802 -- Mirrors AppKit.
        self.length = length
        return self

    def button(self) -> _Kit:
        return self

    def initWithData_(self, data: bytes) -> _Kit:  # noqa: N802 -- Mirrors AppKit.
        self.data = data
        return self

    def setSize_(self, size: tuple[float, float]) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.size = size

    def setTemplate_(self, template: bool) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.template = template

    def setImage_(self, image: object) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.image = image

    def setToolTip_(self, tip: str) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.tip = tip

    def setMenu_(self, menu: object) -> None:  # noqa: N802 -- Mirrors AppKit.
        assert menu is self

    def removeAllItems(self) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.menu.clear()

    def addItem_(self, item: _Item) -> None:  # noqa: N802 -- Mirrors AppKit.
        self.menu.append(item)

    def openURL_(self, url: str) -> bool:  # noqa: N802 -- Mirrors AppKit.
        self.opened.append(url)
        return True

    def setIcon_forFile_options_(  # noqa: N802 -- Mirrors AppKit.
        self,
        image: object,
        path: str,
        options: int,
    ) -> bool:
        self.iconed.append((image, path, options))
        return True


class _Target(Protocol):
    """The target of the menu's lines, as AppKit calls it."""

    def open_(self, sender: _Item, /) -> None: ...
    def quit_(self, sender: _Item, /) -> None: ...


class _Helper:
    """Stands in for PyObjC's AppHelper: runs a call at once, and keeps a later one."""

    def __init__(self) -> None:
        self.later: list[tuple[float, Callable[[], None]]] = []
        self.loops = 0

    def callAfter(  # noqa: N802 -- Mirrors AppHelper.
        self,
        call: Callable[[Report | str], None],
        answer: Report | str,
    ) -> None:
        call(answer)

    def callLater(self, delay: float, call: Callable[[], None]) -> None:  # noqa: N802 -- Mirrors AppHelper.
        self.later.append((delay, call))

    def runEventLoop(self) -> None:  # noqa: N802 -- Mirrors AppHelper.
        self.loops += 1


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    report: Callable[[], Report | str] = _report,
    stop: Callable[[], None] = lambda: None,
) -> tuple[_Kit, _Helper, list[Callable[[], None]]]:
    """Start the menu bar over fake AppKit; return it, its helper, and unrun refreshes."""
    kit, helper = _Kit(), _Helper()
    monkeypatch.setattr(menubar, "_appkit", kit.namespace())
    monkeypatch.setattr(menubar, "_helper", helper)
    pending: list[Callable[[], None]] = []
    menubar.run(report=report, stop=stop, spawn=pending.append)
    return kit, helper, pending


def test_the_menu_offers_quit_before_the_first_status_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kit, helper, pending = _run(monkeypatch)

    assert [item.title for item in kit.menu] == [
        "KnowOp: Checking…",
        "-",
        "Quit KnowOp",
    ]
    assert (kit.tip, helper.loops, len(pending)) == ("KnowOp: Checking…", 1, 1)
    leave = kit.menu[-1]
    assert (leave.action, leave.key, leave.enabled) == ("quit:", "q", True)
    assert isinstance(leave.target, _Object)


def test_the_status_item_shows_the_mark_the_menu_and_refreshes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers: list[Report | str] = [_report(), _report(lab="offline")]
    kit, helper, pending = _run(monkeypatch, report=lambda: answers.pop(0))

    pending.pop()()

    assert (kit.policy, kit.length, kit.size, kit.template) == (
        1,
        -1.0,
        (18.0, 18.0),
        True,
    )
    assert kit.data.startswith(b"<svg")
    assert kit.image is kit
    assert kit.tip == "KnowOp: Connected"
    titles = [item.title for item in kit.menu]
    assert titles[:3] == ["KnowOp: Connected", "-", "alpha.knowop.ai"]
    assert titles[-2:] == ["-", "Quit KnowOp"]
    heading = kit.menu[0]
    assert (heading.action, heading.key, heading.enabled) == (None, "", False)
    (opens,) = [item for item in kit.menu if item.url == _LAB]
    assert (opens.action, opens.key, opens.enabled) == ("open:", "", True)
    assert opens.target is kit.menu[-1].target
    assert isinstance(opens.target, _Object)
    cast("_Target", opens.target).open_(opens)
    assert kit.opened == [f"url:{_LAB}"]

    ((delay, refresh),) = helper.later
    refresh()
    pending.pop()()

    assert delay == 10.0
    assert kit.tip == "KnowOp: Not Connected"
    assert [item.title for item in kit.menu].count("Quit KnowOp") == 1
    assert kit.done == []


def test_quit_stops_the_connect_services_then_ends_the_menu_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done: list[str] = []
    kit, _, _ = _run(monkeypatch, stop=lambda: done.append("stop"))
    leave = kit.menu[-1]

    cast("_Target", leave.target).quit_(leave)

    assert [*done, *kit.done] == ["stop", "terminate"]


def test_quit_ends_the_menu_bar_even_when_a_service_will_not_stop(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse() -> None:
        raise ClientError("launchctl bootout failed with exit 5")

    kit, _, _ = _run(monkeypatch, stop=refuse)
    leave = kit.menu[-1]

    cast("_Target", leave.target).quit_(leave)

    assert kit.done == ["terminate"]
    assert capsys.readouterr().err == (
        "knowop menubar: launchctl bootout failed with exit 5\n"
    )


@pytest.mark.parametrize("present", [True, False], ids=["AppKit", "none"])
def test_this_python_says_why_it_cannot_start_the_menu_bar(
    monkeypatch: pytest.MonkeyPatch,
    present: bool,
) -> None:
    # None in sys.modules fails an import, as a missing module does.
    monkeypatch.setitem(
        sys.modules,
        "AppKit",
        ModuleType("AppKit") if present else None,
    )

    said = menubar.problem()

    assert (said is None) is present
    assert present or "AppKit" in (said or "")


def test_a_file_gets_the_knowop_icon_on_a_dark_square(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    kit = _Kit()
    monkeypatch.setattr(menubar, "_appkit", kit.namespace())

    menubar.set_icon(tmp_path / "knowop")

    assert kit.iconed == [(kit, str(tmp_path / "knowop"), 0)]
    assert kit.data.startswith(b"<svg")
    assert b"<rect" in kit.data


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
