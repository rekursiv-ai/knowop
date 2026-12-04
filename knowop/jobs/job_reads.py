"""Read certificates kept between ``knowop job logs`` and ``results`` commands.

The server signs a read certificate for one job on one node, for an hour
(``read_cert_minutes``). The first read of a job asks for one; later reads of that
job by the same caller of the same server use it again until five minutes before
it expires, as ``tsh`` keeps a Teleport certificate in ``~/.tsh``.

Each job's entry is one file under ``state_dir() / "rekursiv-ai" / "knowop" /
"job-reads" / SERVER``, readable by its owner alone: the key, its certificate, the
node's address and host key, and who it was granted to, as a digest of the server's
URL and the bearer key, never the key itself. A file is replaced whole by one
rename, so a reader sees one entry or the next, never one's key with another's
certificate. An entry of another caller or job, one that does not parse, and one
about to expire are removed when looked up.

Keeping a certificate only saves the next grant, so none of these functions raises
for the folder: one that cannot be read or written (full, read-only, another
owner's) reads as no entry and keeps nothing, and the command reads as if there
were no cache.

Two windows differ. ``knowop job`` stops using an entry five minutes before its
certificate expires (55 minutes of an hour's certificate), and before each use asks
the server whether the job is still the caller's, dropping the entry if not. That
check binds this command alone: the certificate itself, and a copy of the file, read
the job's files on the node for the certificate's whole hour, until the node's line
for the job is revoked.
"""

from __future__ import annotations

from contextlib import suppress
from datetime import timedelta
from typing import TYPE_CHECKING

import hashlib

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from trackinizer.wire.wire_job import Grant

from knowop.lib.files.owner_only import write_private


if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path


__all__ = ["Entry", "drop", "identity", "load", "save"]


class Entry(BaseModel):
    """One job's read key, its certificate, and the caller it was granted to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    identity: str
    """What :func:`identity` returns for the caller the certificate was granted to."""

    private_key: str = Field(repr=False)
    """The key, as ``ssh-keygen`` wrote it."""

    public_key: str
    grant: Grant
    """The certificate, the node it reaches, and when it expires."""


def identity(url: str, api_key: str) -> str:
    """Return the digest that names a caller: the server's URL and its bearer key."""
    return hashlib.sha256(f"{url}\n{api_key}".encode()).hexdigest()


def load(path: Path, *, job: int, caller: str, now: datetime) -> Entry | None:
    """Return the entry at ``path`` when ``caller`` may read ``job`` with it now.

    Args:
      path: The job's entry.
      job: The job to read.
      caller: What :func:`identity` returns for the caller.
      now: The time of day, in UTC.

    Returns:
      entry: The entry; ``None`` when there is none to use. One that does not parse,
        is another caller's or job's, or expires within five minutes is removed.

    """
    entry = _read(path)
    if (
        entry is not None
        and (entry.identity, entry.grant.job_id) == (caller, job)
        and _fresh(entry, now=now)
    ):
        return entry
    _remove(path)
    return None


def save(path: Path, entry: Entry, *, now: datetime) -> None:
    """Replace the entry at ``path`` at once, and remove its server's unusable ones.

    Args:
      path: The job's entry.
      entry: What it now holds.
      now: The time of day, in UTC; an entry that expires within five minutes of it,
        or does not parse, goes.

    """
    try:
        write_private(path, entry.model_dump_json())
    except OSError:
        return
    for other in path.parent.glob("*.json"):
        if other != path and (
            (kept := _read(other)) is None or not _fresh(kept, now=now)
        ):
            _remove(other)


def drop(path: Path, *, serial: int) -> None:
    """Remove the entry at ``path`` if it still holds certificate ``serial``.

    Args:
      path: The job's entry.
      serial: The certificate that failed. An entry another command saved since
        stays, unless it lands between this read and the removal: it goes too, and
        the next read asks for one more certificate.

    """
    entry = _read(path)
    if entry is not None and entry.grant.serial == serial:
        _remove(path)


def _read(path: Path) -> Entry | None:
    """Return the entry at ``path``; ``None`` when it can't be read or parsed."""
    try:
        return Entry.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def _remove(path: Path) -> None:
    """Remove the entry at ``path``, if it is there and may be removed."""
    with suppress(OSError):
        path.unlink()


# The node checks a certificate against its own clock as each ssh session opens. The
# margin covers this computer's clock running behind the node's, and the sessions a
# command opens after its first (``results`` opens ``manifest``, then ``download``).
def _fresh(entry: Entry, *, now: datetime) -> bool:
    """Say whether ``entry`` outlives ``now`` by more than five minutes."""
    return entry.grant.valid_before - timedelta(minutes=5) > now
