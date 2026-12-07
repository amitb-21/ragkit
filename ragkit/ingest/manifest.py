"""The manifest: what each index holds, from which source, and a fingerprint of its chunks, so that
ingesting again embeds only what changed and removes what disappeared (design 7.4)."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

from ragkit.models import ManifestEntry
from ragkit.registry import register


@register("manifest", "memory")
class MemoryManifest:
    def __init__(self) -> None:
        self._entries: dict[str, dict[str, ManifestEntry]] = {}

    async def entries(self, index: str) -> dict[str, ManifestEntry]:
        return dict(self._entries.get(index, {}))

    async def record(self, index: str, entries: Sequence[ManifestEntry]) -> None:
        self._entries.setdefault(index, {}).update({e.doc_id: e for e in entries})

    async def forget(self, index: str, doc_ids: Sequence[str]) -> None:
        for doc_id in doc_ids:
            self._entries.get(index, {}).pop(doc_id, None)


@register("manifest", "sqlite")
class SqliteManifest:
    """Kept beside a file-backed vector store; only the ingesting process writes it."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS manifest ("
                "index_name TEXT NOT NULL, doc_id TEXT NOT NULL, source TEXT NOT NULL, "
                "file_id TEXT NOT NULL, fingerprint TEXT NOT NULL, named INTEGER NOT NULL, "
                "PRIMARY KEY (index_name, doc_id))"
            )
            self._db.commit()

    async def entries(self, index: str) -> dict[str, ManifestEntry]:
        with self._lock:
            rows = self._db.execute(
                "SELECT doc_id, source, file_id, fingerprint, named FROM manifest "
                "WHERE index_name = ?",
                (index,),
            ).fetchall()
        return {
            doc_id: ManifestEntry(doc_id, source, file_id, fingerprint, bool(named))
            for doc_id, source, file_id, fingerprint, named in rows
        }

    async def record(self, index: str, entries: Sequence[ManifestEntry]) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO manifest VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (index, e.doc_id, e.source, e.file_id, e.fingerprint, int(e.named))
                    for e in entries
                ],
            )

    async def forget(self, index: str, doc_ids: Sequence[str]) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "DELETE FROM manifest WHERE index_name = ? AND doc_id = ?",
                [(index, doc_id) for doc_id in doc_ids],
            )


@register("manifest", "pgvector")
class PgManifest:
    """In the database of the pgvector store. Each change commits at once, on a connection of its
    own: an entry dropped before the store is written stays dropped if the write is lost."""

    def __init__(self, dsn: str) -> None:
        from ragkit.stores.postgres import connect, migrate  # needs the pgvector extra

        self._db = connect(dsn)
        migrate(self._db)
        self._lock = threading.Lock()

    async def entries(self, index: str) -> dict[str, ManifestEntry]:
        with self._lock:
            rows = self._db.execute(
                "SELECT doc_id, source, file_id, fingerprint, named FROM manifest "
                "WHERE index_name = %s",
                (index,),
            ).fetchall()
        return {row[0]: ManifestEntry(*row) for row in rows}

    async def record(self, index: str, entries: Sequence[ManifestEntry]) -> None:
        with self._lock, self._db.transaction(), self._db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO manifest VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (index_name, doc_id) DO UPDATE SET source = excluded.source, "
                "file_id = excluded.file_id, fingerprint = excluded.fingerprint, "
                "named = excluded.named",
                [(index, e.doc_id, e.source, e.file_id, e.fingerprint, e.named) for e in entries],
            )

    async def forget(self, index: str, doc_ids: Sequence[str]) -> None:
        with self._lock:
            self._db.execute(
                "DELETE FROM manifest WHERE index_name = %s AND doc_id = ANY(%s)",
                (index, list(doc_ids)),
            )
