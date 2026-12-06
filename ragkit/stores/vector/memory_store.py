"""Brute-force vector store in numpy: the reference for the contract tests and for FAISS.

With a ``directory`` it persists (``save()`` writes the vectors; chunk rows and index metadata are
SQLite files there); without one it lives in memory only. As with the FAISS store, only the writer
opens it with ``recover=True``; other processes delete nothing on open.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ragkit.models import Chunk, EmbedderFingerprint, Filter, ScoredChunk
from ragkit.registry import register
from ragkit.stores.index_meta import IndexMetaStore
from ragkit.stores.metadata import MetadataStore
from ragkit.stores.vector._common import (
    check_query,
    check_upsert,
    file_stem,
    index_from_stem,
    replace_file,
)

_FILE = "vectors.npz"


@register("vector_store", "memory")
class MemoryVectorStore:
    def __init__(
        self,
        directory: str | Path | None = None,
        meta: IndexMetaStore | None = None,
        recover: bool = False,
    ) -> None:
        self._dir = Path(directory) if directory is not None else None
        if self._dir is not None:
            self._dir.mkdir(parents=True, exist_ok=True)
        self._chunks = MetadataStore(self._dir / "metadata.sqlite" if self._dir else ":memory:")
        self._meta = meta or IndexMetaStore(
            self._dir / "index-meta.sqlite" if self._dir else ":memory:"
        )
        self._vectors: dict[str, dict[int, np.ndarray]] = {}
        self._dirty: set[str] = set()
        self._lock = threading.RLock()
        if self._dir is not None:
            self._load()
            if recover:
                self._recover()

    # --- persistence ----------------------------------------------------------------------

    def _read(self) -> dict[str, dict[int, np.ndarray]]:
        assert self._dir is not None
        loaded: dict[str, dict[int, np.ndarray]] = {}
        path = self._dir / _FILE
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    if key.startswith("ids__"):
                        stem = key[len("ids__") :]
                        ids = data[key]
                        matrix = data[f"vec__{stem}"]
                        loaded[index_from_stem(stem)] = {
                            int(i): row for i, row in zip(ids, matrix, strict=True)
                        }
        return loaded

    def _load(self) -> None:
        self._vectors.update(self._read())

    def _recover(self) -> None:
        """Keep rows and vectors in step after a crash: drop whichever has no partner."""
        for name in self._chunks.index_names():
            if name not in self._vectors:
                self._chunks.delete_index(name)
        for name, rows in self._vectors.items():
            row_ids = set(self._chunks.all_ids(name))
            self._chunks.delete_ids(name, sorted(row_ids - rows.keys()))
            for orphan in rows.keys() - row_ids:
                del rows[orphan]

    async def save(self) -> None:
        with self._lock:
            if self._dir is not None:
                self._write()
            for name in sorted(self._dirty):
                self._meta.bump_generation(name)
            self._dirty.clear()

    async def generation(self, index: str) -> int:
        return self._meta.generation(index)

    async def refresh(self, index: str) -> None:
        if self._dir is None:
            return  # the only process that can change it is this one
        fresh = self._read().get(index)  # built before the swap
        with self._lock:
            if fresh is None:
                self._vectors.pop(index, None)
            else:
                self._vectors[index] = fresh

    def _write(self) -> None:
        assert self._dir is not None
        arrays: dict[str, np.ndarray] = {}
        for name, rows in self._vectors.items():
            ids = np.array(sorted(rows), dtype=np.int64)
            dim = next(iter(rows.values())).shape[0] if rows else 0
            matrix = (
                np.stack([rows[int(i)] for i in ids])
                if len(ids)
                else np.zeros((0, dim), dtype=np.float32)
            )
            arrays[f"ids__{file_stem(name)}"] = ids
            arrays[f"vec__{file_stem(name)}"] = matrix
        temp = self._dir / (_FILE + ".tmp")
        with open(temp, "wb") as handle:
            np.savez(handle, **arrays)  # type: ignore[arg-type]
        replace_file(temp, self._dir / _FILE)

    # --- the port -------------------------------------------------------------------------

    async def list_chunks(self, index: str) -> list[Chunk]:
        with self._lock:
            return self._chunks.list_chunks(index)

    async def check_embedder(self, index: str, embedder: EmbedderFingerprint) -> None:
        with self._lock:
            self._meta.check(index, embedder)

    async def upsert(
        self,
        index: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        *,
        embedder: EmbedderFingerprint,
    ) -> None:
        matrix = check_upsert(chunks, vectors, embedder)
        if not chunks:
            return
        with self._lock:
            self._meta.bind(index, embedder)
            old_ids, new_ids = self._chunks.replace_chunks(index, chunks)
            rows = self._vectors.setdefault(index, {})
            self._dirty.add(index)
            for old in old_ids:
                rows.pop(old, None)
            for new_id, row in zip(new_ids, matrix, strict=True):
                rows[new_id] = row.copy()

    async def delete_doc(self, index: str, doc_id: str) -> None:
        with self._lock:
            rows = self._vectors.get(index, {})
            removed_ids = self._chunks.delete_doc(index, doc_id)
            for removed in removed_ids:
                rows.pop(removed, None)
            if removed_ids:
                self._dirty.add(index)

    async def search(
        self, index: str, vector: np.ndarray, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]:
        with self._lock:
            rows = self._vectors.get(index)
            if not rows:
                check_query(vector, len(vector) if np.ndim(vector) == 1 else 0, k)
                return []
            dim = next(iter(rows.values())).shape[0]
            query = check_query(vector, dim, k)
            allowed = self._chunks.matching_ids(index, flt)
            if allowed is None:
                allowed = self._chunks.all_ids(index)
            ids = sorted(set(allowed) & rows.keys())
            if not ids:
                return []
            scores = np.stack([rows[i] for i in ids]) @ query
            order = np.argsort(-scores, kind="stable")[:k]
            chosen = [ids[int(i)] for i in order]
            found = self._chunks.get_chunks(index, chosen)
            return [
                ScoredChunk(found[i], float(scores[int(pos)]), "dense")
                for pos, i in zip(order, chosen, strict=True)
                if i in found
            ]
