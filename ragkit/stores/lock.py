"""One writer per index directory.

The writer drops what looks like the leftovers of a crash when it opens the store, so a second
writer would delete the first one's unsaved chunks. The lock is an operating-system lock on a file,
which the system releases when the process dies: a crashed ingest never blocks the next one. The
file itself stays behind and means nothing on its own. Readers do not take the lock.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

LOCK_FILE = "ingest.lock"
_PG_LOCK = 0x7261676C


class IndexLockedError(ValueError):
    """Another process is writing to the index directory."""


@contextmanager
def pg_writer_lock(dsn: str) -> Iterator[None]:
    """The same for PostgreSQL: an advisory lock held by a connection of its own, which the server
    releases when the connection ends. One ingest at a time per database."""
    from ragkit.stores.postgres import connect

    db = connect(dsn)
    try:
        row = db.execute("SELECT pg_try_advisory_lock(%s)", (_PG_LOCK,)).fetchone()
        if row is None or not row[0]:
            raise IndexLockedError(
                "another ingest is writing to this database; wait for it to finish and run this "
                "again"
            )
        yield
    finally:
        db.close()


@contextmanager
def writer_lock(directory: str | Path) -> Iterator[None]:
    """Hold the write lock of ``directory``; fails at once if someone else holds it."""
    path = Path(directory) / LOCK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path)
    try:
        lock.acquire(timeout=0)
    except Timeout as error:
        raise IndexLockedError(
            f"another ingest is writing to {directory} (lock file {path.as_posix()}); wait for it "
            "to finish and run this again"
        ) from error
    try:
        yield
    finally:
        lock.release()
