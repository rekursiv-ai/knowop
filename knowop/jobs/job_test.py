"""The ``knowop job`` commands: verb routing, and every flow against fake ssh and server."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast, override

import hashlib
import io
import json
import re
import shutil
import subprocess
import time

from trackinizer.client.errors import ClientError
from trackinizer.lib.userdirs import data_dir, state_dir
from trackinizer.trax.commands import TraxArgumentParser
from trackinizer.trax.context import CWD, ERR_STREAM
from trackinizer.wire.wire_job import GrantStatus, JobView, StartBody, SubmitBody

import pytest

from knowop.jobs import host_job, job_records
from knowop.jobs.conftest import (
    _COMMIT,
    _PUBLIC,
    _fake_source,
    _grant,
    _job,
    _Rig,
    _Server,
    _Time,
    allowed,
    outs,
    scratches,
    snapshotted,
)
from knowop.jobs.job import JOB_WORD, Job, Rig, results_dir
from knowop.jobs.job_ssh import GateError, SubprocessRunner, Tools


if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    import argparse

    from trackinizer.client.client import Client


_BASE = "b" * 40
_HEAD = "c" * 40


def _no_client() -> Client:
    raise AssertionError("the command must not reach the server")


@pytest.fixture
def world() -> _Rig:
    return _Rig()


def _submit(
    world: _Rig,
    *,
    command: tuple[str, ...] = ("true",),
    gpus: int = 1,
    label: str = "",
    follow: bool = False,
    include_untracked: bool = False,
    node: str | None = None,
    campaign: str = "",
) -> None:
    Job.run_submit(
        world.rig,
        command=command,
        gpus=gpus,
        minutes=10,
        label=label,
        follow=follow,
        include_untracked=include_untracked,
        node=node,
        campaign=campaign,
    )


# -- Verb routing.


def _capture_run(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []

    def run(cls: type[Job], verb: str, args: object, factory: object) -> None:
        del cls, verb, factory
        seen.append(args)

    monkeypatch.setattr(Job, "run", classmethod(run))
    return seen


@pytest.mark.parametrize(
    "rest",
    [
        [],
        ["help"],
        ["--help"],
        ["-h"],
        ["submit", "--help"],
        ["submit", "--gpus", "2", "-h"],
        ["logs", "7", "help"],
        ["help", "extra"],
        ["submit", "--help", "--", "python", "x.py"],
    ],
)
def test_help_is_shown_without_running_anything(
    rest: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(JOB_WORD, rest, _no_client)

    out = capsys.readouterr().out
    assert out.startswith("Usage: knowop job submit")
    assert seen == []


def test_the_parser_writes_through_trax_echo(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run inside another program, argparse's own writes would reach its terminal.

    A verb's error comes from its subparser, which argparse builds from the same class.
    """
    parser = Job.make_parser()
    err = io.StringIO()

    token = ERR_STREAM.set(err)
    try:
        with pytest.raises(SystemExit):
            parser.parse_args(["submit", "--gpus", "x"])
    finally:
        ERR_STREAM.reset(token)

    assert isinstance(parser, TraxArgumentParser)
    assert "knowop job submit: error: argument --gpus" in err.getvalue()
    assert capsys.readouterr() == ("", "")


def test_the_help_names_the_flags_that_choose_the_server(
    capsys: pytest.CaptureFixture[str],
) -> None:
    Job.dispatch(JOB_WORD, ["help"], _no_client)

    assert "--profile NAME, --host HOST and --port N go before the verb" in (
        capsys.readouterr().out
    )


def test_a_help_flag_after_the_double_dash_belongs_to_the_job(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(
        JOB_WORD,
        ["submit", "--gpus", "2", "--label", "a b", "--", "python", "x.py", "--help"],
        _no_client,
    )

    (args,) = seen
    assert capsys.readouterr().out == ""
    parsed = vars(cast("argparse.Namespace", args))
    assert parsed["action"] == "submit"
    assert parsed["command"] == ("python", "x.py", "--help")
    assert (parsed["gpus"], parsed["label"]) == (2, "a b")


@pytest.mark.parametrize(
    "rest",
    [["submit", "--label", "help", "--", "true"], ["results", "7", "--to", "help"]],
)
def test_the_word_help_as_a_flags_value_is_not_a_request_for_help(
    rest: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(JOB_WORD, rest, _no_client)

    assert len(seen) == 1
    assert capsys.readouterr().out == ""


def test_help_before_a_double_dash_wins_over_what_follows(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(JOB_WORD, ["help", "--", "x"], _no_client)

    assert seen == []
    assert capsys.readouterr().out.startswith("Usage: knowop job submit")


def test_a_second_double_dash_stays_in_the_job_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(JOB_WORD, ["submit", "--", "sh", "-c", "x", "--", "y"], _no_client)

    parsed = vars(cast("argparse.Namespace", seen[0]))
    assert parsed["command"] == ("sh", "-c", "x", "--", "y")


def test_submit_defaults_to_one_gpu_and_ten_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(JOB_WORD, ["submit", "--", "true"], _no_client)

    args = seen[0]
    names = ("gpus", "minutes", "label", "follow", "include_untracked", "campaign")
    assert [getattr(args, name) for name in names] == [1, 10, "", False, False, ""]


def test_submit_names_its_campaign_by_its_brief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(
        JOB_WORD,
        ["submit", "--campaign", "Issue#7", "--", "true"],
        _no_client,
    )

    assert vars(cast("argparse.Namespace", seen[0]))["campaign"] == "Issue#7"


def test_node_and_host_are_mutually_exclusive() -> None:
    with pytest.raises(ClientError, match="choose --host or --node"):
        Job.dispatch(
            JOB_WORD,
            ["submit", "--host", "mine", "--node", "gpu-node", "--", "true"],
            _no_client,
        )


def test_submit_takes_include_untracked_as_a_flag_before_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(
        JOB_WORD,
        ["submit", "--include-untracked", "--", "true", "--include-untracked"],
        _no_client,
    )

    parsed = vars(cast("argparse.Namespace", seen[0]))
    assert parsed["include_untracked"] is True
    assert parsed["command"] == ("true", "--include-untracked")


def test_the_other_verbs_never_include_untracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture_run(monkeypatch)

    Job.dispatch(JOB_WORD, ["logs", "7"], _no_client)

    assert vars(cast("argparse.Namespace", seen[0]))["include_untracked"] is False


@pytest.mark.parametrize(
    "rest",
    [["nonsense"], ["logs"], ["logs", "seven"], ["results", "7", "--to"]],
)
def test_a_malformed_command_is_refused_before_any_request(rest: list[str]) -> None:
    with pytest.raises(SystemExit) as err:
        Job.dispatch(JOB_WORD, rest, _no_client)

    assert err.value.code == 2


def test_submit_needs_a_command() -> None:
    with pytest.raises(ClientError, match="after --"):
        Job.dispatch(JOB_WORD, ["submit"], _no_client)


def test_only_submit_takes_a_command() -> None:
    with pytest.raises(ClientError, match="only submit"):
        Job.dispatch(JOB_WORD, ["logs", "7", "--", "x"], _no_client)


def test_the_command_is_matched_by_the_word_job() -> None:
    assert Job.matches(JOB_WORD)
    assert not Job.matches("host")


# -- The verbs that reach only the server.


@pytest.mark.parametrize(
    ("rest", "calls"),
    [
        (["status"], [("jobs", None), ("host_jobs", None)]),
        (["status", "7"], [("host_job", 7), ("job", 7)]),
        (["cancel", "7"], [("host_cancel", 7), ("cancel", 7)]),
        (["secret", "HF_TOKEN", "del"], [("delete_secret", "HF_TOKEN")]),
    ],
)
def test_a_verb_that_reaches_only_the_server_needs_no_ssh(
    rest: list[str],
    calls: list[tuple[str, object]],
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", "")

    Job.dispatch(JOB_WORD, rest, world.factory)

    assert world.server.calls == calls


def test_secrets_lists_the_names_the_server_holds(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world.server.names = ["HF_TOKEN", "WANDB_API_KEY"]

    Job.dispatch(JOB_WORD, ["secrets"], world.factory)

    assert capsys.readouterr().out == "HF_TOKEN\nWANDB_API_KEY\n"


# -- submit.


@pytest.mark.parametrize(("node", "campaign"), [(None, ""), ("gpu-node", "Issue#7")])
def test_submit_uploads_the_bundle_starts_the_job_and_prints_only_its_id(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    node: str | None,
    campaign: str,
) -> None:
    bundled = _fake_source(monkeypatch, tmp_path, base=_BASE)
    world.node.bases = [_BASE]
    world.server.grants = [
        GrantStatus(state="pending"),
        GrantStatus(state="ready", grant=_grant()),
    ]
    saved = data_dir() / "rekursiv-ai" / "trax" / "job" / "trax.example" / "7"
    saved.mkdir(parents=True)

    with _caller_in(tmp_path):
        _submit(
            world,
            command=("python", "x.py"),
            label="try",
            gpus=2,
            node=node,
            campaign=campaign,
        )

    assert snapshotted == [tmp_path]
    captured = capsys.readouterr()
    assert captured.out == "7\n"
    assert captured.err == (
        "snapshot: 5 files at aaaaaaaaaaaa\n"
        "job 7: requested, waiting for a node\n"
        "bundle: 12 bytes, on base bbbbbbbbbbbb\n"
    )
    assert [name for name, _ in world.server.calls] == [
        "submit",
        "grant",
        "grant",
        "start",
        "job",
    ]
    submit = cast("SubmitBody", world.server.calls[0][1])
    assert (submit.gpus, submit.minutes, submit.label) == (2, 10, "try")
    assert (submit.argv, submit.commit) == (["python", "x.py"], _COMMIT)
    assert submit.public_key == _PUBLIC
    assert (submit.node, submit.campaign) == (node, campaign)
    assert world.server.calls[1:3] == [("grant", (7, 25)), ("grant", (7, 25))]
    start = cast("tuple[int, StartBody]", world.server.calls[3][1])
    assert start[0] == 7
    assert start[1].bundle_sha256 == hashlib.sha256(b"b" * 12).hexdigest()
    assert (start[1].commit, start[1].bundle_bytes) == (_COMMIT, 12)
    assert world.server.calls[4] == ("job", 7)
    assert bundled == [[_BASE]]
    assert outs == ["thin.bundle"]
    assert scratches[0].startswith("job-")
    assert world.node.uploaded == [b"b" * 12]
    assert [words[0] for words in world.node.words] == ["bases", "upload"]
    assert [each.name for each in saved.iterdir()] == ["src.bundle"]
    assert (saved / "src.bundle").read_bytes() == b"b" * 12
    assert not world.node.keygen_dirs[0].exists()
    assert world.time.slept == [2]
    assert world.time.now == 25 + 2


@pytest.mark.parametrize("include", [False, True])
def test_submit_tells_the_snapshot_whether_to_send_secret_named_files(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    include: bool,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)

    _submit(world, include_untracked=include)

    assert allowed == [include]


def test_submit_says_which_untracked_files_the_snapshot_took(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path, untracked=("new.py", "sub/c.txt"))

    _submit(world)

    lines = capsys.readouterr().err.splitlines()
    assert lines[:2] == [
        "snapshot: 5 files at aaaaaaaaaaaa",
        "untracked files sent (2): new.py, sub/c.txt",
    ]


@pytest.mark.parametrize(
    ("head", "line"),
    [
        ("", "snapshot: 5 files at aaaaaaaaaaaa"),
        (_COMMIT, "snapshot: 5 files at aaaaaaaaaaaa"),
        (_HEAD, "snapshot: 5 files at aaaaaaaaaaaa (HEAD cccccccccccc)"),
    ],
    ids=["no head", "clean", "own commit"],
)
def test_submit_names_head_when_the_snapshot_is_a_commit_of_its_own(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    head: str,
    line: str,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path, head=head)

    _submit(world)

    assert capsys.readouterr().err.splitlines()[0] == line


def test_submit_says_once_that_a_shallow_clone_goes_whole_as_its_own_commit(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path, head=_HEAD, shallow=True)

    _submit(world)

    assert capsys.readouterr().err.splitlines()[:4] == [
        "snapshot: 5 files at aaaaaaaaaaaa (HEAD cccccccccccc)",
        "job 7: requested, waiting for a node",
        "shallow clone: sending a full snapshot of HEAD cccccccccccc as its own commit",
        "bundle: 12 bytes, full",
    ]


def test_submit_names_at_most_ten_untracked_files_and_counts_the_rest(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    names = tuple(f"f{number:02d}.py" for number in range(13))
    _ = _fake_source(monkeypatch, tmp_path, untracked=names)

    _submit(world)

    line = capsys.readouterr().err.splitlines()[1]
    assert line == (
        "untracked files sent (13): " + ", ".join(names[:10]) + " and 3 more"
    )


def test_submit_shows_an_untracked_name_that_holds_a_control_character_escaped(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path, untracked=("a\x1b[2Jb.py",))

    _submit(world)

    captured = capsys.readouterr().err
    assert "\x1b" not in captured
    assert "untracked files sent (1): a\\x1b[2Jb.py" in captured


def _repo_with_a_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stand in a real repository with an untracked ``.env``."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("print(1)\n")
    config = tmp_path / "gitconfig"
    # Detached maintenance can outlive the commit and race the snapshot's reads.
    config.write_text(
        "[user]\n\tname = t\n\temail = t@example.com\n"
        "[maintenance]\n\tauto = false\n[gc]\n\tauto = 0\n",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for args in (["init", "--quiet"], ["add", "-A"], ["commit", "--quiet", "-m", "x"]):
        _ = subprocess.run(  # noqa: S603 -- fixed git argv on a tmp_path repo.
            ["git", "-C", str(repo), *args],  # noqa: S607 -- git is the tool under test.
            check=True,
            capture_output=True,
        )
    (repo / ".env").write_text("TOKEN=x\n")
    monkeypatch.chdir(repo)


def test_a_snapshot_that_refuses_a_secret_ends_the_submit_before_any_job_is_asked_for(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _repo_with_a_secret(monkeypatch, tmp_path)

    with pytest.raises(ClientError, match=r"look like secrets: \.env\. "):
        _submit(world)

    assert world.server.calls == []


def test_include_untracked_sends_the_secret_named_file_and_says_so(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _repo_with_a_secret(monkeypatch, tmp_path)

    _submit(world, include_untracked=True)

    captured = capsys.readouterr()
    assert captured.out == "7\n"
    assert "untracked files sent (1): .env\n" in captured.err


def test_a_bad_flag_is_named_before_any_job_is_asked_for(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)

    with pytest.raises(
        ClientError,
        match=(
            r"^invalid job: gpus: Input should be less than or equal to 8; "
            r"minutes: Input should be greater than or equal to 1$"
        ),
    ):
        Job.run_submit(
            world.rig,
            command=("true",),
            gpus=9,
            minutes=0,
            label="",
            follow=False,
            include_untracked=False,
        )

    assert world.server.calls == []


def test_a_bad_argument_is_named_by_its_position(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)

    with pytest.raises(
        ClientError,
        match=r"^invalid job: argv\.1: String should match",
    ):
        _submit(world, command=("python", "a\x00b"))


def test_a_campaign_that_is_not_a_brief_is_refused_before_any_job_is_asked_for(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)

    with pytest.raises(
        ClientError,
        match=r"^invalid job: campaign: String should match",
    ):
        _submit(world, campaign="campaign/Issue#7")

    assert world.server.calls == []


def test_a_refused_grant_prints_the_reason_and_exits_one_without_uploading(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.grants = [GrantStatus(state="refused", reason="no credit left")]

    with pytest.raises(SystemExit) as err:
        _submit(world)

    assert err.value.code == 1
    assert capsys.readouterr().err.endswith("refused: no credit left\n")
    assert world.node.words == []
    assert not world.node.keygen_dirs[0].exists()


def test_a_refusal_with_no_reason_says_so(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.grants = [GrantStatus(state="refused")]

    with pytest.raises(SystemExit):
        _submit(world)

    assert capsys.readouterr().err.endswith("refused: no reason given\n")


def test_a_grant_that_is_ready_without_a_certificate_is_polled_again(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.grants = [
        GrantStatus(state="ready"),
        GrantStatus(state="ready", grant=_grant()),
    ]

    _submit(world)

    assert [name for name, _ in world.server.calls].count("grant") == 2


def test_no_grant_in_ten_minutes_names_the_job_to_cancel(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.grants = [GrantStatus(state="pending")]

    with pytest.raises(
        ClientError,
        match=r"^no certificate was granted within 10 minutes$",
    ):
        _submit(world)

    assert world.time.now == 600
    assert capsys.readouterr().err.endswith(
        "knowop job: job 7 was submitted; 'knowop job cancel 7' releases it\n",
    )


def test_a_bundle_over_the_nodes_limit_is_refused_before_the_upload(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path, size=100_001)

    with pytest.raises(
        ClientError,
        match=r"^the bundle is 100001 bytes; this node takes at most 100000$",
    ):
        _submit(world)

    assert [words[0] for words in world.node.words] == ["bases"]


def test_a_bundle_exactly_at_the_nodes_limit_is_sent(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path, size=100_000)

    _submit(world)

    assert len(world.node.uploaded[0]) == 100_000


def test_an_integrity_failure_on_a_thin_bundle_retries_once_with_a_full_one(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundled = _fake_source(monkeypatch, tmp_path, base=_BASE)
    world.node.bases = [_BASE]
    world.node.upload_codes = [3, 0]

    _submit(world)

    assert bundled == [[_BASE], []]
    assert outs == ["thin.bundle", "full.bundle"]
    assert [words[0] for words in world.node.words] == ["bases", "upload", "upload"]
    assert capsys.readouterr().err.splitlines()[2:5] == [
        "bundle: 12 bytes, on base bbbbbbbbbbbb",
        "the node rejected the thin bundle; sending a full bundle",
        "bundle: 12 bytes, full",
    ]


@pytest.mark.parametrize("code", [2, 5, 255])
def test_any_other_upload_failure_is_not_retried(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    code: int,
) -> None:
    bundled = _fake_source(monkeypatch, tmp_path, base=_BASE)
    world.node.bases = [_BASE]
    world.node.upload_codes = [code]

    with pytest.raises(ClientError):
        _submit(world)

    assert len(bundled) == 1


def test_an_integrity_failure_on_a_full_bundle_stops(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.node.upload_codes = [3]

    with pytest.raises(ClientError, match="integrity"):
        _submit(world)

    assert [words[0] for words in world.node.words] == ["bases", "upload"]
    assert "knowop job cancel 7" in capsys.readouterr().err


def test_a_reply_for_another_commit_is_refused(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.node.reply_commit = "c" * 40

    with pytest.raises(
        ClientError,
        match=(
            r"^the node stored something other than what was sent; "
            r"nothing was started$"
        ),
    ):
        _submit(world)

    assert not any(name == "start" for name, _ in world.server.calls)


@pytest.mark.parametrize("waiting", ["requested", "placed", "granted", "starting"])
def test_the_job_is_waited_on_until_it_is_queued(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    waiting: str,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.views = [_job(waiting), _job("queued")]

    _submit(world)

    assert capsys.readouterr().out == "7\n"
    assert [name for name, _ in world.server.calls].count("job") == 2
    assert world.time.slept == [2, 2]


@pytest.mark.parametrize(
    ("state", "reason", "line"),
    [
        ("failed", "no node has room", "job 7 failed: no node has room"),
        ("expired", "", "job 7 expired: no reason given"),
        ("cancelled", "stopped", "job 7 cancelled: stopped"),
    ],
)
def test_a_job_that_ends_after_the_start_prints_why_and_exits_one(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    state: str,
    reason: str,
    line: str,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.views = [_job("starting"), _job(state, reason=reason)]

    with pytest.raises(SystemExit) as err:
        _submit(world)

    assert err.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.endswith(f"{line}\n")


def test_a_job_that_completed_before_anyone_looked_is_a_success(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.views = [_job("completed")]

    _submit(world)

    assert capsys.readouterr().out == "7\n"


def test_a_job_that_never_queues_is_reported_after_five_minutes(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)
    world.server.views = [_job("starting")]

    with pytest.raises(ClientError, match=r"^job 7 was not queued within 5 minutes$"):
        _submit(world)

    assert world.time.slept == [2] * 150
    assert world.time.now == 300


def test_follow_streams_the_log_after_the_id_is_printed(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = _fake_source(monkeypatch, tmp_path)

    _submit(world, follow=True)

    assert capsys.readouterr().out == "7\né line\n"
    assert world.node.words[-1] == ["logs", "--follow"]
    assert ("read_grant", (7, _PUBLIC)) in world.server.calls


def test_submit_end_to_end_on_a_real_repository(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("print(1)\n")
    config = tmp_path / "gitconfig"
    # Detached maintenance can outlive the commit and race the snapshot's reads.
    config.write_text(
        "[user]\n\tname = t\n\temail = t@example.com\n"
        "[maintenance]\n\tauto = false\n[gc]\n\tauto = 0\n",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for args in (["init", "--quiet"], ["add", "-A"], ["commit", "--quiet", "-m", "x"]):
        _ = subprocess.run(  # noqa: S603 -- fixed git argv on a tmp_path repo.
            ["git", "-C", str(repo), *args],  # noqa: S607 -- git is the tool under test.
            check=True,
            capture_output=True,
        )
    (repo / "new.py").write_text("print(2)\n")
    monkeypatch.chdir(repo)

    _submit(world, command=("python", "new.py"))

    assert capsys.readouterr().out == "7\n"
    submit = cast("SubmitBody", world.server.calls[0][1])
    assert len(submit.commit) == 40
    assert world.node.uploaded[0].startswith(b"# v2 git bundle")


# -- logs and results.


def test_logs_ask_for_a_read_certificate_and_decode_the_stream_as_text(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Job.run_logs(world.rig, 7, follow=False)

    assert capsys.readouterr().out == "é line\n"
    assert world.server.calls == [
        ("job", 7),
        ("read_grant", (7, _PUBLIC)),
        ("grant_serial", (7, 9, 25)),
    ]
    assert world.node.words == [["logs"]]
    assert not world.node.keygen_dirs[0].exists()


def test_bytes_in_a_log_that_are_not_text_are_replaced(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world.node.log_chunks = [b"ok \xff", b"\n"]

    Job.run_logs(world.rig, 7, follow=False)

    assert capsys.readouterr().out == "ok \ufffd\n"


# The log is the job's own bytes: a colour may reach the terminal, a command to it
# (set the clipboard, move the cursor, a one-character C1 CSI) is shown instead.
def test_a_log_shows_terminal_commands_instead_of_sending_them(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world.node.log_chunks = [
        b"\x1b[31mred\x1b[0m\t\x1b]52;c;aGk=\x07 \x1b[2J\x1b[A ",
        "\x9b6n\r\n".encode(),
    ]

    Job.run_logs(world.rig, 7, follow=False)

    assert capsys.readouterr().out == (
        "\x1b[31mred\x1b[0m\t\\x1b]52;c;aGk=\\x07 \\x1b[2J\\x1b[A \\x9b6n\r\n"
    )


def test_a_refused_read_grant_exits_one(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world.server.read_grants = [GrantStatus(state="refused", reason="too many grants")]

    with pytest.raises(SystemExit) as err:
        Job.run_logs(world.rig, 7, follow=False)

    assert err.value.code == 1
    assert "too many grants" in capsys.readouterr().err


class _Impatient(_Server):
    """Answers a read grant ``pending`` after ``took`` seconds, not the wait given."""

    def __init__(self, time: _Time, *, took: float) -> None:
        super().__init__(time)
        self.took = took

    @override
    def job_grant_serial(self, job_id: int, serial: int, *, wait: float) -> GrantStatus:
        polls = [name for name, _ in self.calls].count("grant_serial")
        # Bounds the test when nothing paces the polls; the deadline never moves.
        assert polls < 1_000, "the grant was polled in a tight loop"
        self.time.now += self.took
        return super().job_grant_serial(job_id, serial, wait=wait)


@pytest.mark.parametrize(("took", "slept"), [(0, [1] * 600), (1, [])])
def test_a_server_that_answers_early_is_polled_at_most_once_a_second(
    world: _Rig,
    took: float,
    slept: list[float],
) -> None:
    world.server = _Impatient(world.time, took=took)
    world.server.read_grants = [GrantStatus(state="pending")]

    with pytest.raises(
        ClientError,
        match=r"^no certificate was granted within 10 minutes$",
    ):
        Job.run_logs(world.rig, 7, follow=False)

    assert world.time.slept == slept


def test_ctrl_c_while_following_ends_quietly_and_removes_the_key(world: _Rig) -> None:
    world.node.interrupt = True

    with pytest.raises(SystemExit) as err:
        Job.run_logs(world.rig, 7, follow=True)

    assert err.value.code == 130
    assert not world.node.keygen_dirs[0].exists()


def test_results_download_into_the_default_directory_and_write_job_json(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Job.run_results(world.rig, 7, to=None)

    saved = data_dir() / "rekursiv-ai" / "trax" / "job" / "trax.example" / "7"
    assert sorted(each.name for each in saved.iterdir()) == ["job.json", "out"]
    assert (saved / "out" / "a.txt").read_bytes() == b"alpha"
    assert (saved / "out" / "d" / "b.bin").read_bytes() == b"beta"
    text = (saved / "job.json").read_text()
    assert text == f"{_job('queued').model_dump_json(indent=2)}\n"
    assert "public_key" not in json.loads(text)
    assert capsys.readouterr().out == (
        f"results: {saved / 'out'} (2 downloaded, 0 already held)\n"
    )
    assert [words[0] for words in world.node.words] == ["manifest", "download"]
    assert world.server.calls == [
        ("job", 7),
        ("read_grant", (7, _PUBLIC)),
        ("grant_serial", (7, 9, 25)),
    ]


def test_results_to_a_directory_skip_what_it_already_holds(
    world: _Rig,
    tmp_path: Path,
) -> None:
    target = tmp_path / "mine"
    Job.run_results(world.rig, 7, to=str(target))
    world.node.words.clear()

    Job.run_results(world.rig, 7, to=str(target))

    assert (target / "out" / "a.txt").read_bytes() == b"alpha"
    assert [words[0] for words in world.node.words] == ["manifest"]


@contextmanager
def _caller_in(directory: Path) -> Generator[None]:
    """Make ``directory`` the caller's, as the daemon does, not this process's."""
    token = CWD.set(str(directory))
    try:
        yield
    finally:
        CWD.reset(token)


def test_results_to_a_directory_inside_the_repository_are_refused(
    world: _Rig,
    tmp_path: Path,
) -> None:
    repo = (tmp_path / "repo").resolve()
    (repo / "sub").mkdir(parents=True)
    _ = subprocess.run(  # noqa: S603 -- fixed git argv on a tmp_path repo.
        ["git", "-C", str(repo), "init", "--quiet"],  # noqa: S607 -- git is the tool under test.
        check=True,
        capture_output=True,
    )
    with _caller_in(repo / "sub"):
        for inside in ("here", "../deeper/still", str(repo / "x")):
            with pytest.raises(
                ClientError,
                match=(
                    rf"^--to {re.escape(inside)} is inside the repository at "
                    rf"{re.escape(str(repo))}; results are not kept in a worktree$"
                ),
            ):
                Job.run_results(world.rig, 7, to=inside)

    assert world.server.calls == []
    assert world.node.words == []


def test_results_outside_any_repository_may_go_anywhere(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    with _caller_in(plain):
        Job.run_results(world.rig, 7, to="relative")
        Job.run_results(world.rig, 7, to="~/from-home")

    assert (plain / "relative" / "out" / "a.txt").exists()
    assert (tmp_path / "home" / "from-home" / "out" / "a.txt").exists()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://Trax.Example", "trax.example"),
        ("http://127.0.0.1:8765/api", "127.0.0.1_8765"),
        ("https://trax.example:443", "trax.example_443"),
    ],
)
def test_a_servers_results_live_in_a_directory_named_by_its_host_and_port(
    url: str,
    expected: str,
) -> None:
    assert results_dir(url, 7, None) == (
        data_dir() / "rekursiv-ai" / "trax" / "job" / expected / "7"
    )


def test_a_server_url_without_a_host_has_no_results_directory() -> None:
    with pytest.raises(ClientError, match=r"^'trax.example' names no server host$"):
        results_dir("trax.example", 7, None)


# -- A read certificate kept between commands.


def _granted(world: _Rig) -> int:
    return [name for name, _ in world.server.calls].count("read_grant")


def test_a_second_read_within_the_certificates_life_asks_for_no_new_one(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    world.server.calls.clear()

    Job.run_logs(world.rig, 7, follow=False)
    Job.run_results(world.rig, 7, to=None)

    assert capsys.readouterr().out.startswith("é line\né line\nresults: ")
    # Each command asks the server once whether the job is still the caller's.
    assert world.server.calls == [("job", 7), ("job", 7)]
    assert [words[0] for words in world.node.words] == [
        "logs",
        "logs",
        "manifest",
        "download",
    ]
    assert world.node.keys == ["PRIVATE 1\n"] * 4
    assert len(world.node.keygen_dirs) == 1
    assert not world.node.keygen_dirs[0].exists()


def test_a_state_folder_that_cannot_be_written_never_stops_a_read(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = state_dir() / "rekursiv-ai" / "knowop"
    folder.mkdir(parents=True)
    folder.chmod(0o500)
    try:
        Job.run_logs(world.rig, 7, follow=False)
    finally:
        folder.chmod(0o700)

    assert capsys.readouterr().out == "é line\n"
    assert world.node.words == [["logs"]]
    assert not (folder / "job-reads").exists()
    Job.run_logs(world.rig, 7, follow=False)
    Job.run_logs(world.rig, 7, follow=False)
    assert capsys.readouterr().out == "é line\né line\n"
    assert _granted(world) == 2


@pytest.mark.parametrize(("later_sec", "granted"), [(3_299, 1), (3_300, 2)])
def test_a_certificate_is_asked_for_again_five_minutes_before_it_expires(
    world: _Rig,
    later_sec: int,
    granted: int,
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    world.time.now = later_sec

    Job.run_logs(world.rig, 7, follow=False)

    assert _granted(world) == granted


@pytest.mark.parametrize(
    ("field", "value"),
    # Over http the server's directory is the same; the caller is not.
    [("api_key", "key-ana"), ("base_url", "http://trax.example")],
)
def test_another_key_or_server_never_reads_with_the_kept_certificate(
    world: _Rig,
    field: str,
    value: str,
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    setattr(world.server, field, value)

    Job.run_logs(world.rig, 7, follow=False)

    assert _granted(world) == 2
    assert world.node.keys == ["PRIVATE 1\n", "PRIVATE 2\n"]


def test_a_new_key_on_the_server_replaces_the_kept_certificate(world: _Rig) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    world.server.api_key = "key-ana"
    Job.run_logs(world.rig, 7, follow=False)
    world.server.api_key = "key-jan"

    Job.run_logs(world.rig, 7, follow=False)

    assert _granted(world) == 3
    assert world.node.keys[-1] == "PRIVATE 3\n"


class _Disowned(_Server):
    """Refuses to show job 7 to this caller, with ``status``."""

    def __init__(self, time: _Time, *, status: int) -> None:
        super().__init__(time)
        self.status = status

    @override
    def job_view(self, job_id: int) -> JobView:
        self.calls.append(("job", job_id))
        raise ClientError(f"GET /jobs/7 -> {self.status}", status_code=self.status)


def _logs(rig: Rig) -> None:
    Job.run_logs(rig, 7, follow=False)


def _results(rig: Rig) -> None:
    Job.run_results(rig, 7, to=None)


@pytest.mark.parametrize("status", [401, 403, 404, 410])
@pytest.mark.parametrize("verb", [_logs, _results], ids=["logs", "results"])
def test_a_kept_certificate_is_dropped_unused_once_the_server_refuses_the_job(
    world: _Rig,
    status: int,
    verb: Callable[[Rig], None],
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    world.node.keygen_dirs.clear()
    world.server = _Disowned(world.time, status=status)

    with pytest.raises(ClientError, match=f"-> {status}$"):
        verb(world.rig)

    assert world.node.words == [["logs"]]
    assert world.node.keygen_dirs == []
    assert world.server.calls == [("job", 7)]
    reads = state_dir() / "rekursiv-ai" / "knowop" / "job-reads" / "trax.example"
    assert list(reads.iterdir()) == []


def test_a_kept_certificate_ssh_cannot_use_is_dropped_and_asked_for_once_more(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    capsys.readouterr()
    world.node.refused = 1

    Job.run_logs(world.rig, 7, follow=False)

    assert capsys.readouterr().out == "é line\n"
    assert _granted(world) == 2
    assert world.node.keys == ["PRIVATE 1\n", "PRIVATE 1\n", "PRIVATE 2\n"]
    world.node.keys.clear()
    Job.run_logs(world.rig, 7, follow=False)
    assert world.node.keys == ["PRIVATE 2\n"]


def test_a_kept_certificate_ssh_cannot_use_is_gone_even_when_no_new_one_is_granted(
    world: _Rig,
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    world.node.refused = 1
    world.server.read_grants = [GrantStatus(state="refused", reason="job gone")]

    with pytest.raises(SystemExit):
        Job.run_logs(world.rig, 7, follow=False)

    reads = state_dir() / "rekursiv-ai" / "knowop" / "job-reads" / "trax.example"
    assert list(reads.iterdir()) == []


@pytest.mark.parametrize("kept", [False, True])
def test_a_new_certificate_ssh_cannot_use_is_not_asked_for_again(
    world: _Rig,
    *,
    kept: bool,
) -> None:
    if kept:
        Job.run_logs(world.rig, 7, follow=False)
    world.node.refused = 2

    with pytest.raises(GateError) as err:
        Job.run_logs(world.rig, 7, follow=False)

    assert err.value.exit_code == 255
    assert _granted(world) == 1 + kept


def test_a_kept_certificate_is_kept_once_the_node_has_answered(
    world: _Rig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    capsys.readouterr()
    world.node.log_exit = 255

    with pytest.raises(GateError):
        Job.run_logs(world.rig, 7, follow=False)

    # The log reached the terminal once: a retry would print it again.
    assert capsys.readouterr().out == "é line\n"
    assert _granted(world) == 1
    assert [
        str(each.relative_to(state_dir())) for each in state_dir().rglob("*.json")
    ] == ["rekursiv-ai/knowop/job-reads/trax.example/7.json"]


@pytest.mark.parametrize("code", [2, 4])
def test_a_kept_certificate_the_gate_refuses_is_not_asked_for_again(
    world: _Rig,
    code: int,
) -> None:
    Job.run_logs(world.rig, 7, follow=False)
    world.node.log_exit = code

    with pytest.raises(GateError):
        Job.run_logs(world.rig, 7, follow=False)

    assert _granted(world) == 1


# -- The real rig: found tools, or one plain error before any job exists.


def _nothing_on_path(name: str) -> None:
    del name


def _everything_in_bin(name: str) -> str:
    return f"/bin/{name}"


def test_a_missing_ssh_fails_before_the_server_hears_of_a_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", _nothing_on_path)

    with pytest.raises(ClientError, match=r"^ssh was not found on PATH$"):
        Job.dispatch(JOB_WORD, ["submit", "--", "true"], _no_client)


@pytest.mark.parametrize("rest", [["logs", "7"], ["results", "7"]])
def test_a_missing_ssh_fails_once_the_job_is_found_to_be_a_gpu_jobs(
    rest: list[str],
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", _nothing_on_path)

    with pytest.raises(ClientError, match=r"^ssh was not found on PATH$"):
        Job.dispatch(JOB_WORD, rest, world.factory)

    assert world.server.calls == [("host_job", 7)]


def test_the_real_rig_runs_ssh_through_a_subprocess_runner(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", _everything_in_bin)
    seen: list[Rig] = []

    def run_logs(cls: type[Job], rig: Rig, job: int, *, follow: bool) -> None:
        del cls, job, follow
        seen.append(rig)

    monkeypatch.setattr(Job, "run_logs", classmethod(run_logs))

    Job.dispatch(JOB_WORD, ["logs", "7"], world.factory)

    (rig,) = seen
    assert isinstance(rig.runner, SubprocessRunner)
    assert rig.sleep is time.sleep
    assert rig.clock is time.monotonic
    assert abs(rig.now() - datetime.now(UTC)) < timedelta(minutes=1)
    assert rig.tools == Tools(ssh="/bin/ssh", ssh_keygen="/bin/ssh-keygen")
    assert rig.client is world.server


# -- A job on one of the person's own hosts: no ssh, the pushed commit.


class _HostCalls:
    """Stands in for ``host_job``'s three flows, recording what each was given."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        view_state: str = "",
    ) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.view_state = view_state
        monkeypatch.setattr(host_job, "run_submit", self._submit)
        monkeypatch.setattr(host_job, "run_logs", self._logs)
        monkeypatch.setattr(host_job, "run_results", self._results)
        monkeypatch.setattr(job_records, "host_view", self._view)

    def _submit(self, client: object, **fields: object) -> int:
        del client
        self.calls.append(("submit", fields))
        return 9

    def _logs(self, client: object, job: int, **fields: object) -> None:
        del client
        self.calls.append(("logs", {"job": job, **fields}))
        sink = fields["sink"]
        assert isinstance(sink, io.BytesIO)
        _ = sink.write(b"line\n")

    def _results(self, client: object, view: object, **fields: object) -> None:
        del client
        self.calls.append(("results", {"view": view, **fields}))

    def _view(self, client: object, job: int) -> object:
        del client
        return f"view {job}" if self.view_state else None


def test_submit_with_a_host_names_the_pushed_commit_and_needs_no_ssh(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", "")
    host = _HostCalls(monkeypatch)

    with _caller_in(tmp_path):
        Job.dispatch(
            JOB_WORD,
            ["submit", "--host", "gx10", "--memory", "8G", "--gpus", "0", "--", "x"],
            world.factory,
        )

    [(verb, fields)] = host.calls
    assert verb == "submit"
    assert fields == {
        "repo": tmp_path,
        "host": "gx10",
        "command": ("x",),
        "gpus": 0,
        "memory_mb": 8_192,
        "minutes": 10,
        "label": "",
        "sleep": time.sleep,
        "clock": time.monotonic,
    }
    assert capsys.readouterr().out == "9\n"
    assert world.server.calls == []


def test_submit_with_a_host_caps_its_memory_at_32g_unless_told(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    host = _HostCalls(monkeypatch)

    Job.dispatch(
        JOB_WORD,
        ["submit", "--host", "gx10", "--follow", "--", "x"],
        world.factory,
    )

    assert [verb for verb, _ in host.calls] == ["submit", "logs"]
    assert host.calls[0][1]["memory_mb"] == 32_768
    assert host.calls[1][1]["follow"] is True
    assert capsys.readouterr().out == "9\nline\n"


@pytest.mark.parametrize(
    ("rest", "why"),
    [
        (["submit", "--memory", "8G", "--", "x"], "--memory caps a job on a host"),
        (
            ["submit", "--host", "gx10", "--include-untracked", "--", "x"],
            "--include-untracked has nothing to send",
        ),
        (
            ["submit", "--host", "gx10", "--memory", "lots", "--", "x"],
            "--memory: 'lots' is not a size",
        ),
        (
            ["submit", "--host", "gx10", "--campaign", "Issue#7", "--", "x"],
            "a job on your own computer is charged to no campaign",
        ),
    ],
)
def test_a_host_submit_that_cannot_be_sent_is_refused(
    rest: list[str],
    why: str,
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _HostCalls(monkeypatch)

    with pytest.raises(ClientError, match=why):
        Job.dispatch(JOB_WORD, rest, world.factory)

    assert host.calls == []


def test_logs_and_results_of_a_host_job_come_by_relay_with_no_ssh(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", "")
    host = _HostCalls(monkeypatch, view_state="running")

    Job.dispatch(JOB_WORD, ["logs", "9", "-f"], world.factory)
    Job.dispatch(JOB_WORD, ["results", "9", "--to", str(tmp_path / "r")], world.factory)

    assert capsys.readouterr().out == "line\n"
    assert [verb for verb, _ in host.calls] == ["logs", "results"]
    assert (host.calls[0][1]["job"], host.calls[0][1]["follow"]) == (9, True)
    assert host.calls[1][1] == {"view": "view 9", "results": tmp_path / "r"}


def test_a_host_log_interrupted_exits_130(
    world: _Rig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(client: object, job: int, **fields: object) -> None:
        del client, job, fields
        raise KeyboardInterrupt

    _ = _HostCalls(monkeypatch, view_state="running")
    monkeypatch.setattr(host_job, "run_logs", interrupted)

    with pytest.raises(SystemExit) as exited:
        Job.dispatch(JOB_WORD, ["logs", "9"], world.factory)

    assert exited.value.code == 130


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
