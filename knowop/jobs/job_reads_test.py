"""Read certificates kept between commands: one file each, whole, for one caller."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from threading import Event, Thread
from typing import TYPE_CHECKING

import stat

from trackinizer.wire.wire_job import Grant

import pytest

from knowop.jobs import job_reads
from knowop.jobs.job_reads import Entry, drop, identity, load, save


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


_BLOB = "AAAAC3NzaC1lZDI1NTE5AAAAIPtWmP3ce7m3hrwpxvm9x5s3WnCClGsA5R5nJ9J25ir1"
_PUBLIC = f"ssh-ed25519 {_BLOB}"
_EXPIRES = datetime(2026, 10, 21, 12, tzinfo=UTC)
_EARLY = _EXPIRES - timedelta(hours=1)
_JAN = identity("https://trax.example", "key-jan")


def _entry(
    *,
    serial: int = 3,
    job: int = 7,
    caller: str = _JAN,
    expires: datetime = _EXPIRES,
) -> Entry:
    grant = Grant.model_validate(
        {
            "job_id": job,
            "serial": serial,
            "role": "ro",
            "node": {
                "name": "gpu-node-b",
                "host": "203.0.113.7",
                "port": 22,
                "user": f"rai-ext-job-{job}",
                "host_key": _PUBLIC,
            },
            "certificate": f"ssh-ed25519-cert-v01@openssh.com CERT{serial}",
            "valid_before": expires.isoformat(),
            "max_bundle_bytes": 100,
        },
    )
    return Entry(
        identity=caller,
        private_key=f"PRIVATE {serial}\n",
        public_key=_PUBLIC,
        grant=grant,
    )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "job-reads" / "trax.example" / "7.json"


def test_an_entry_saved_is_loaded_whole_and_only_its_owner_may_read_it(
    path: Path,
) -> None:
    save(path, _entry(), now=_EARLY)

    assert load(path, job=7, caller=_JAN, now=_EARLY) == _entry()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.parent.parent.stat().st_mode) == 0o700


@pytest.fixture
def locked(path: Path) -> Generator[Path]:
    """Hold one entry in a server folder its owner may read but not change."""
    save(path, _entry(serial=3), now=_EARLY)
    path.parent.chmod(0o500)
    try:
        yield path
    finally:
        path.parent.chmod(0o700)


def test_saving_where_nothing_may_be_written_keeps_nothing_and_raises_nothing(
    locked: Path,
) -> None:
    save(locked, _entry(serial=4), now=_EARLY)
    save(locked.parent / "sub" / "7.json", _entry(serial=4), now=_EARLY)

    assert load(locked, job=7, caller=_JAN, now=_EARLY) == _entry(serial=3)
    assert not (locked.parent / "sub").exists()


def test_an_entry_that_cannot_be_removed_is_still_not_used(locked: Path) -> None:
    assert load(locked, job=8, caller=_JAN, now=_EARLY) is None
    drop(locked, serial=3)

    assert locked.exists()


def test_an_entry_that_cannot_be_read_is_none(path: Path) -> None:
    save(path, _entry(serial=3), now=_EARLY)
    path.chmod(0o000)

    assert load(path, job=7, caller=_JAN, now=_EARLY) is None
    assert not path.exists()


def test_no_entry_is_none(path: Path) -> None:
    assert load(path, job=7, caller=_JAN, now=_EARLY) is None


@pytest.mark.parametrize(
    ("job", "caller"),
    [
        (7, identity("https://trax.example", "key-ana")),
        (7, identity("https://other.example", "key-jan")),
        (8, _JAN),
    ],
    ids=["another key", "another server", "another job"],
)
def test_an_entry_of_another_caller_or_job_is_ignored_and_removed(
    path: Path,
    job: int,
    caller: str,
) -> None:
    save(path, _entry(), now=_EARLY)

    assert load(path, job=job, caller=caller, now=_EARLY) is None
    assert not path.exists()


@pytest.mark.parametrize(
    ("left", "kept"),
    [(timedelta(minutes=5, microseconds=1), True), (timedelta(minutes=5), False)],
)
def test_an_entry_is_used_until_five_minutes_before_it_expires(
    path: Path,
    left: timedelta,
    kept: bool,
) -> None:
    save(path, _entry(), now=_EARLY)

    found = load(path, job=7, caller=_JAN, now=_EXPIRES - left)

    assert (found is not None, path.exists()) == (kept, kept)


@pytest.mark.parametrize("text", ["", "{", '{"identity": "x"}'])
def test_an_entry_that_does_not_parse_is_removed(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(text)

    assert load(path, job=7, caller=_JAN, now=_EARLY) is None
    assert not path.exists()


def test_saving_removes_the_servers_unusable_entries_and_nothing_else(
    path: Path,
) -> None:
    folder = path.parent
    folder.mkdir(parents=True)
    expiring = folder / "8.json"
    expiring.write_text(_entry(job=8, expires=_EARLY).model_dump_json())
    broken = folder / "9.json"
    broken.write_text("{")
    another = folder / "10.json"
    another.write_text(_entry(job=10, caller="ana").model_dump_json())
    staged = folder / ".11.json.x1y2"
    staged.write_text("{")
    elsewhere = folder.parent / "other.example" / "8.json"
    elsewhere.parent.mkdir()
    elsewhere.write_text(_entry(job=8, expires=_EARLY).model_dump_json())

    save(path, _entry(), now=_EARLY)

    assert sorted(each.name for each in folder.iterdir()) == [
        ".11.json.x1y2",
        "10.json",
        "7.json",
    ]
    assert elsewhere.exists()


def test_saving_replaces_the_entry_and_leaves_no_staging_file(path: Path) -> None:
    save(path, _entry(serial=3), now=_EARLY)

    save(path, _entry(serial=4), now=_EARLY)

    assert load(path, job=7, caller=_JAN, now=_EARLY) == _entry(serial=4)
    assert [each.name for each in path.parent.iterdir()] == ["7.json"]


def test_drop_removes_the_entry_only_while_it_holds_the_failed_certificate(
    path: Path,
) -> None:
    save(path, _entry(serial=4), now=_EARLY)

    drop(path, serial=3)
    assert path.exists()
    drop(path, serial=4)
    assert not path.exists()
    drop(path, serial=4)


def test_drop_removes_an_entry_saved_between_its_read_and_its_removal(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save(path, _entry(serial=3), now=_EARLY)
    read = job_reads._read

    def replaced_meanwhile(at: Path) -> Entry | None:
        found = read(at)
        save(path, _entry(serial=4), now=_EARLY)
        return found

    monkeypatch.setattr(job_reads, "_read", replaced_meanwhile)

    drop(path, serial=3)

    # The newer certificate is lost; the next read asks for one more.
    assert load(path, job=7, caller=_JAN, now=_EARLY) is None


def test_drop_is_quiet_when_another_command_removed_the_entry_first(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save(path, _entry(serial=3), now=_EARLY)
    read = job_reads._read

    def removed_meanwhile(at: Path) -> Entry | None:
        found = read(at)
        at.unlink()
        return found

    monkeypatch.setattr(job_reads, "_read", removed_meanwhile)

    drop(path, serial=3)

    assert not path.exists()


def test_drop_leaves_an_entry_that_does_not_parse_to_the_next_lookup(
    path: Path,
) -> None:
    path.parent.mkdir(parents=True)
    path.write_text("{")

    drop(path, serial=3)

    assert path.exists()


def test_identity_names_the_server_and_the_key_and_holds_neither() -> None:
    same = identity("https://trax.example", "key-jan")

    assert same == _JAN
    assert (
        len(
            {
                _JAN,
                identity("https://trax.example", "key-ana"),
                identity("https://trax.example:8443", "key-jan"),
                identity("https://trax.example", ""),
                identity("https://trax.example\nkey", "-jan"),
            },
        )
        == 5
    )
    assert "key-jan" not in same
    assert "trax.example" not in same


def test_the_private_key_is_never_shown() -> None:
    assert "PRIVATE" not in repr(_entry())


def _replace(path: Path, stop: Event) -> None:
    serial = 3
    while not stop.is_set():
        save(path, _entry(serial=serial), now=_EARLY)
        serial = 7 - serial


def test_a_reader_sees_one_whole_entry_while_another_writer_replaces_it(
    path: Path,
) -> None:
    save(path, _entry(serial=3), now=_EARLY)
    stop = Event()
    writer = Thread(target=_replace, args=(path, stop))
    writer.start()
    try:
        seen = [load(path, job=7, caller=_JAN, now=_EARLY) for _ in range(200)]
    finally:
        stop.set()
        writer.join()

    assert None not in seen
    assert {(each.grant.serial, each.private_key) for each in seen if each} <= {
        (3, "PRIVATE 3\n"),
        (4, "PRIVATE 4\n"),
    }


if __name__ == "__main__":
    from knowop.lib.testing.runner import test_main

    test_main(__file__)
