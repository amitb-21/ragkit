"""FAISS vector store: one ``IndexIDMap`` over ``IndexFlatIP`` per index (exact search).

Vectors live in FAISS; chunk text and metadata live in SQLite (``MetadataStore``), joined by the
integer IDs. Everything is kept under one directory (by default ``data/indexes``, which is
git-ignored): ``<index>.faiss`` files, ``metadata.sqlite`` and ``index-meta.sqlite``.

Filters are applied inside the search (an ID selector), so a selective filter still returns ``k``
results when they exist. ``save()`` writes the FAISS files; chunk rows are committed at once.

``generation(index)`` counts the saves that changed an index; a long-running reader compares it with
the one it loaded and calls ``refresh(index)`` when it moved.

Only the writer, the ingesting process, opens the store with ``recover=True``, which drops whatever
a crashed ingest left without its partner (rerun ingestion to repair). Every other process opens it
without deleting anything: what looks orphaned may be the unsaved work of a running ingest. There
must be only one writer at a time.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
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


def _selector(ids: Sequence[int]) -> Any:
    return faiss.IDSelectorBatch(np.asarray(list(ids), dtype=np.int64))


@register("vector_store", "faiss")
class FaissVectorStore:
    def __init__(
        self,
        path: str | Path = "data/indexes",
        meta: IndexMetaStore | None = None,
        recover: bool = False,
    ) -> None:
        self._dir = Path(path)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._chunks = MetadataStore(self._dir / "metadata.sqlite")
        self._meta = meta or IndexMetaStore(self._dir / "index-meta.sqlite")
        self._indexes: dict[str, Any] = {}
        self._dirty: set[str] = set()
        self._lock = threading.RLock()
        self._load()
        if recover:
            self._recover()

    # --- persistence ----------------------------------------------------------------------

    def _file(self, index: str) -> Path:
        return self._dir / f"{file_stem(index)}.faiss"

    def _load(self) -> None:
        for file in sorted(self._dir.glob("*.faiss")):
            self._indexes[index_from_stem(file.stem)] = faiss.read_index(str(file))

    def _recover(self) -> None:
        """Keep rows and vectors in step after a crash: drop whichever has no partner."""
        for name in self._chunks.index_names():
            if name not in self._indexes:  # rows whose vectors were never saved
                self._chunks.delete_index(name)
        for name, idx in self._indexes.items():
            vector_ids = {int(i) for i in faiss.vector_to_array(idx.id_map)}
            row_ids = set(self._chunks.all_ids(name))
            self._chunks.delete_ids(name, sorted(row_ids - vector_ids))
            orphans = sorted(vector_ids - row_ids)
            if orphans:
                idx.remove_ids(_selector(orphans))
                self._dirty.add(name)

    async def save(self) -> None:
        with self._lock:
            for name in sorted(self._dirty):
                target = self._file(name)
                temp = target.with_suffix(".faiss.tmp")
                faiss.write_index(self._indexes[name], str(temp))
                replace_file(temp, target)
                self._meta.bump_generation(
                    name
                )  # after the file: a reader that sees it can load it
            self._dirty.clear()

    async def generation(self, index: str) -> int:
        return self._meta.generation(index)

    async def refresh(self, index: str) -> None:
        file = self._file(index)
        fresh = faiss.read_index(str(file)) if file.is_file() else None  # built before the swap
        with self._lock:
            if fresh is None:
                self._indexes.pop(index, None)
            else:
                self._indexes[index] = fresh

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
            idx = self._indexes.get(index)
            if idx is None:
                idx = faiss.IndexIDMap(faiss.IndexFlatIP(embedder.dim))
                self._indexes[index] = idx
            elif idx.d != embedder.dim:
                raise ValueError(
                    f"index {index!r} holds {idx.d}-dimensional vectors, got {embedder.dim}"
                )
            old_ids, new_ids = self._chunks.replace_chunks(index, chunks)
            if old_ids:
                idx.remove_ids(_selector(old_ids))
            idx.add_with_ids(matrix, np.asarray(new_ids, dtype=np.int64))
            self._dirty.add(index)

    async def delete_doc(self, index: str, doc_id: str) -> None:
        with self._lock:
            removed = self._chunks.delete_doc(index, doc_id)
            idx = self._indexes.get(index)
            if removed and idx is not None:
                idx.remove_ids(_selector(removed))
                self._dirty.add(index)

    async def search(
        self, index: str, vector: np.ndarray, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]:
        with self._lock:
            idx = self._indexes.get(index)
            if idx is None or idx.ntotal == 0:
                check_query(vector, len(vector) if np.ndim(vector) == 1 else 0, k)
                return []
            query = check_query(vector, idx.d, k)
            allowed = self._chunks.matching_ids(index, flt)
            params = None
            selector = None
            if allowed is not None:
                if not allowed:
                    return []
                selector = _selector(allowed)
                params = faiss.SearchParameters()
                params.sel = selector
            fetch = min(k, idx.ntotal)
            while True:
                scores, ids = idx.search(query.reshape(1, -1), fetch, params=params)
                hit_ids = [int(i) for i in ids[0] if i != -1]
                found = self._chunks.get_chunks(index, hit_ids)
                results = [
                    ScoredChunk(found[int(i)], float(s), "dense")
                    for i, s in zip(ids[0], scores[0], strict=True)
                    if i != -1 and int(i) in found
                ]
                # While a writer is busy, some saved vectors may have no row any more; look
                # further until there are k results or nothing is left to look at.
                exhausted = len(hit_ids) < fetch or fetch >= idx.ntotal
                if len(results) >= k or exhausted:
                    break
                fetch = min(2 * fetch, idx.ntotal)
            del selector  # kept alive until the searches have finished
            return results[:k]
