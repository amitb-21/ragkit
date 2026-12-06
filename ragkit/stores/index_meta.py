"""Index metadata: which embedder built each index, and the check that refuses a different one.

Vectors from different embedders are not comparable, so adding to or querying an index with another
embedder would return poor results with no error at all. The vector stores call
:meth:`IndexMetaStore.bind` when adding and expose :meth:`IndexMetaStore.check` as
``check_embedder``, which ingestion and dense search call before doing anything else.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from ragkit.embed.fingerprint import describe, differences, from_json, to_json
from ragkit.models import EmbedderFingerprint


class EmbedderMismatchError(ValueError):
    """The index was built with a different embedder than the one in use."""


class IndexMetaStore:
    """SQLite-backed record of each index's embedder fingerprint."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS index_meta ("
                "index_name TEXT PRIMARY KEY, fingerprint TEXT NOT NULL)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS generations ("
                "index_name TEXT PRIMARY KEY, generation INTEGER NOT NULL)"
            )
            self._db.commit()

    def generation(self, index: str) -> int:
        """How many saves have changed the index; 0 if none has."""
        with self._lock:
            row = self._db.execute(
                "SELECT generation FROM generations WHERE index_name = ?", (index,)
            ).fetchone()
        return int(row[0]) if row else 0

    def bump_generation(self, index: str) -> int:
        """Record a committed change. The count never goes back, not even when the index is
        deleted and rebuilt, so a reader always notices."""
        with self._lock:
            self._db.execute(
                "INSERT INTO generations (index_name, generation) VALUES (?, 1) "
                "ON CONFLICT(index_name) DO UPDATE SET generation = generation + 1",
                (index,),
            )
            self._db.commit()
        return self.generation(index)

    def get(self, index: str) -> EmbedderFingerprint | None:
        with self._lock:
            row = self._db.execute(
                "SELECT fingerprint FROM index_meta WHERE index_name = ?", (index,)
            ).fetchone()
        return from_json(row[0]) if row else None

    def bind(self, index: str, fingerprint: EmbedderFingerprint) -> None:
        """Before adding: record the embedder on first use, refuse a different one afterwards."""
        stored = self.get(index)
        if stored is None:
            with self._lock:
                self._db.execute(
                    "INSERT INTO index_meta (index_name, fingerprint) VALUES (?, ?)",
                    (index, to_json(fingerprint)),
                )
                self._db.commit()
            return
        self._require_same(index, stored, fingerprint)

    def check(self, index: str, fingerprint: EmbedderFingerprint) -> None:
        """Before querying: refuse if the index was built with a different embedder."""
        stored = self.get(index)
        if stored is not None:
            self._require_same(index, stored, fingerprint)

    def forget(self, index: str) -> None:
        """Drop the record (when the index itself is deleted and will be rebuilt)."""
        with self._lock:
            self._db.execute("DELETE FROM index_meta WHERE index_name = ?", (index,))
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @staticmethod
    def _require_same(
        index: str, stored: EmbedderFingerprint, current: EmbedderFingerprint
    ) -> None:
        if stored == current:
            return
        what = "; ".join(differences(stored, current))
        raise EmbedderMismatchError(
            f"index {index!r} was built with embedder {describe(stored)}, but the current "
            f"embedder is {describe(current)}; differences: {what}. "
            "Vectors from different embedders are not comparable, so re-index: build a new index "
            "version (bump index_version) or delete this index and ingest again."
        )
