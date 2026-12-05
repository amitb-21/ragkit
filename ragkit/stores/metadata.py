"""SQLite store for chunk text and metadata, joined to vector indexes by integer IDs.

FAISS stores vectors only, so each chunk gets an integer ID here (never reused after a delete) that
is also its ID in the vector index. Replacing a chunk gives it a new ID, so the old vector is
removed and the new one added.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragkit.models import Chunk, Filter
from ragkit.stores.filters import is_unrestricted, matches

_CHUNK = 500  # ids per statement (SQLite limits the number of variables)
_COLUMNS = "id, chunk_id, doc_id, text, embed_text, start_off, end_off, heading_path, metadata"


def _chunk(row: tuple[Any, ...]) -> Chunk:
    """A Chunk from a row selected with ``_COLUMNS``."""
    return Chunk(
        chunk_id=row[1],
        doc_id=row[2],
        text=row[3],
        embed_text=row[4],
        start=row[5],
        end=row[6],
        heading_path=tuple(json.loads(row[7])),
        metadata=json.loads(row[8]),
    )


class MetadataStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.RLock()
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS chunks ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "index_name TEXT NOT NULL, chunk_id TEXT NOT NULL, doc_id TEXT NOT NULL, "
                "text TEXT NOT NULL, embed_text TEXT NOT NULL, "
                "start_off INTEGER NOT NULL, end_off INTEGER NOT NULL, "
                "heading_path TEXT NOT NULL, metadata TEXT NOT NULL, "
                "UNIQUE (index_name, chunk_id))"
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (index_name, doc_id)")

    def replace_chunks(self, index: str, chunks: Sequence[Chunk]) -> tuple[list[int], list[int]]:
        """Store ``chunks``; a chunk ID already present is replaced. Returns the IDs of the rows
        that were replaced and the new IDs, in the order of ``chunks``."""
        chunk_ids = [c.chunk_id for c in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("duplicate chunk_id in one batch")
        old_ids: list[int] = []
        new_ids: list[int] = []
        with self._lock, self._db:
            for start in range(0, len(chunk_ids), _CHUNK):
                part = chunk_ids[start : start + _CHUNK]
                marks = ",".join("?" * len(part))
                rows = self._db.execute(
                    f"SELECT id FROM chunks WHERE index_name = ? AND chunk_id IN ({marks})",
                    [index, *part],
                ).fetchall()
                old_ids.extend(int(r[0]) for r in rows)
            self._delete_rows(old_ids)
            for c in chunks:
                cursor = self._db.execute(
                    "INSERT INTO chunks (index_name, chunk_id, doc_id, text, embed_text, "
                    "start_off, end_off, heading_path, metadata) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        index,
                        c.chunk_id,
                        c.doc_id,
                        c.text,
                        c.embed_text,
                        c.start,
                        c.end,
                        json.dumps(list(c.heading_path)),
                        json.dumps(dict(c.metadata)),
                    ),
                )
                new_ids.append(int(cursor.lastrowid or 0))
        return old_ids, new_ids

    def get_chunks(self, index: str, ids: Sequence[int]) -> dict[int, Chunk]:
        found: dict[int, Chunk] = {}
        with self._lock:
            for start in range(0, len(ids), _CHUNK):
                part = list(ids[start : start + _CHUNK])
                marks = ",".join("?" * len(part))
                rows = self._db.execute(
                    f"SELECT {_COLUMNS} FROM chunks WHERE index_name = ? AND id IN ({marks})",
                    [index, *part],
                ).fetchall()
                for row in rows:
                    found[int(row[0])] = _chunk(row)
        return found

    def list_chunks(self, index: str) -> list[Chunk]:
        """Every chunk of an index in ID order, which is the order they were (last) stored."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_COLUMNS} FROM chunks WHERE index_name = ? ORDER BY id", (index,)
            ).fetchall()
        return [_chunk(row) for row in rows]

    def delete_doc(self, index: str, doc_id: str) -> list[int]:
        """Remove every chunk of a document; returns the removed IDs."""
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT id FROM chunks WHERE index_name = ? AND doc_id = ?", (index, doc_id)
            ).fetchall()
            ids = [int(r[0]) for r in rows]
            self._delete_rows(ids)
        return ids

    def delete_ids(self, index: str, ids: Sequence[int]) -> None:
        with self._lock, self._db:
            self._delete_rows(list(ids), index)

    def delete_index(self, index: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM chunks WHERE index_name = ?", (index,))

    def matching_ids(self, index: str, flt: Filter | None) -> list[int] | None:
        """IDs of the chunks that pass ``flt``; ``None`` means no restriction."""
        if is_unrestricted(flt):
            return None
        with self._lock:
            rows = self._db.execute(
                "SELECT id, metadata FROM chunks WHERE index_name = ?", (index,)
            ).fetchall()
        return [int(i) for i, raw in rows if matches(json.loads(raw), flt)]

    def all_ids(self, index: str) -> list[int]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM chunks WHERE index_name = ? ORDER BY id", (index,)
            ).fetchall()
        return [int(r[0]) for r in rows]

    def count(self, index: str) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM chunks WHERE index_name = ?", (index,)
            ).fetchone()
        return int(row[0])

    def index_names(self) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT index_name FROM chunks ORDER BY index_name"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _delete_rows(self, ids: Sequence[int], index: str | None = None) -> None:
        for start in range(0, len(ids), _CHUNK):
            part = list(ids[start : start + _CHUNK])
            marks = ",".join("?" * len(part))
            if index is None:
                self._db.execute(f"DELETE FROM chunks WHERE id IN ({marks})", part)
            else:
                self._db.execute(
                    f"DELETE FROM chunks WHERE index_name = ? AND id IN ({marks})", [index, *part]
                )
