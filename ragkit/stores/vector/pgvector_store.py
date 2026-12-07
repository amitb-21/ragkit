"""PostgreSQL with pgvector: vectors, text and metadata in one table (design 8).

Writes are one transaction until ``save()``: this process sees them at once, others only after the
commit, and a process that dies leaves the last saved state. There is nothing to recover.

Scores are inner products, as in the FAISS store. A search without a filter may use the index's
HNSW index (approximate); PostgreSQL's planner scans exactly instead when it judges that cheaper (a
small index, a large ``k``). With a filter the search is exact, because an approximate index filters
after finding neighbours and can return fewer than ``k``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.types.json import Jsonb

from ragkit.embed.fingerprint import from_json, to_json
from ragkit.models import Chunk, EmbedderFingerprint, Filter, ScoredChunk
from ragkit.registry import register
from ragkit.stores.filters import is_unrestricted
from ragkit.stores.index_meta import IndexMetaStore
from ragkit.stores.postgres import connect, migrate
from ragkit.stores.vector._common import check_query, check_upsert

_COLUMNS = "chunk_id, doc_id, text, embed_text, start_off, end_off, heading_path, metadata"
_HNSW_MAX_DIM = 2000  # pgvector cannot index longer vectors: those indexes are searched exactly
_EF_SEARCH = (100, 1000)  # at least, and the most pgvector allows


def _chunk(row: Sequence[Any]) -> Chunk:
    return Chunk(
        chunk_id=row[0],
        doc_id=row[1],
        text=row[2],
        embed_text=row[3],
        start=row[4],
        end=row[5],
        heading_path=tuple(row[6]),
        metadata=row[7],
    )


def _conditions(flt: Filter | None) -> tuple[list[sql.SQL], list[Any]]:
    """``ragkit.stores.filters.matches`` as SQL: a missing key, an empty list and an empty list of
    options never match."""
    where: list[sql.SQL] = []
    params: list[Any] = []
    if flt is None or is_unrestricted(flt):
        return where, params
    for key, value in flt.equals.items():
        where.append(sql.SQL("metadata -> %s::text = %s::jsonb"))
        params += [key, json.dumps(value)]
    for key, options in flt.any_of.items():
        where.append(
            sql.SQL(
                "jsonb_exists(metadata, %s::text) AND EXISTS (SELECT 1 FROM jsonb_array_elements("
                "CASE WHEN jsonb_typeof(metadata -> %s::text) = 'array' "
                "THEN metadata -> %s::text ELSE jsonb_build_array(metadata -> %s::text) END"
                ") AS item(value) WHERE item.value = ANY(%s::text[]::jsonb[]))"
            )
        )
        params += [key, key, key, key, [json.dumps(option) for option in options]]
    return where, params


@register("vector_store", "pgvector")
class PgVectorStore:
    def __init__(self, dsn: str, recover: bool = False) -> None:
        self._db = connect(dsn)
        migrate(self._db)
        register_vector(self._db)
        self._dirty: set[str] = set()
        self._lock = threading.RLock()  # one connection: one statement at a time

    def close(self) -> None:
        """Close the connection; what was not saved is gone."""
        with self._lock:
            self._db.close()

    def _begin(self) -> None:
        """Open the transaction that ``save()`` commits, if none is open."""
        if self._db.info.transaction_status.name == "IDLE":
            self._db.execute("BEGIN")

    def _fingerprint(self, index: str) -> EmbedderFingerprint | None:
        row = self._db.execute(
            "SELECT fingerprint FROM index_meta WHERE index_name = %s", (index,)
        ).fetchone()
        return from_json(row[0]) if row else None

    # --- persistence ----------------------------------------------------------------------

    async def save(self) -> None:
        await asyncio.to_thread(self._save)

    def _save(self) -> None:
        with self._lock:
            if self._db.info.transaction_status.name == "IDLE":
                return
            for index in sorted(self._dirty):
                self._db.execute(
                    "INSERT INTO generations (index_name, generation) VALUES (%s, 1) "
                    "ON CONFLICT (index_name) DO UPDATE "
                    "SET generation = generations.generation + 1",
                    (index,),
                )
                self._ensure_hnsw(index)
            self._db.execute("COMMIT")
            self._dirty.clear()

    def _ensure_hnsw(self, index: str) -> None:
        fingerprint = self._fingerprint(index)
        if fingerprint is None or fingerprint.dim > _HNSW_MAX_DIM:
            return
        name = "chunks_hnsw_" + hashlib.sha256(index.encode("utf-8")).hexdigest()[:16]
        self._db.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON chunks USING hnsw "
                "((embedding::vector({})) vector_ip_ops) WHERE index_name = {}"
            ).format(sql.Identifier(name), sql.Literal(fingerprint.dim), sql.Literal(index))
        )

    async def generation(self, index: str) -> int:
        return await asyncio.to_thread(self._generation, index)

    def _generation(self, index: str) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT generation FROM generations WHERE index_name = %s", (index,)
            ).fetchone()
        return int(row[0]) if row else 0

    async def refresh(self, index: str) -> None:
        return None  # every query reads the committed state

    # --- the port -------------------------------------------------------------------------

    async def list_chunks(self, index: str) -> list[Chunk]:
        return await asyncio.to_thread(self._list_chunks, index)

    def _list_chunks(self, index: str) -> list[Chunk]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_COLUMNS} FROM chunks WHERE index_name = %s ORDER BY id".encode(),
                (index,),
            ).fetchall()
        return [_chunk(row) for row in rows]

    async def check_embedder(self, index: str, embedder: EmbedderFingerprint) -> None:
        await asyncio.to_thread(self._check_embedder, index, embedder)

    def _check_embedder(self, index: str, embedder: EmbedderFingerprint) -> None:
        with self._lock:
            stored = self._fingerprint(index)
        if stored is not None:
            IndexMetaStore.require_same(index, stored, embedder)

    async def upsert(
        self,
        index: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        *,
        embedder: EmbedderFingerprint,
    ) -> None:
        matrix = check_upsert(chunks, vectors, embedder)
        if chunks:
            await asyncio.to_thread(self._upsert, index, chunks, matrix, embedder)

    def _upsert(
        self,
        index: str,
        chunks: Sequence[Chunk],
        matrix: np.ndarray,
        embedder: EmbedderFingerprint,
    ) -> None:
        with self._lock:
            self._check_embedder(index, embedder)
            self._begin()
            with self._db.transaction(), self._db.cursor() as cursor:  # a savepoint
                cursor.execute(
                    "INSERT INTO index_meta (index_name, fingerprint) VALUES (%s, %s) "
                    "ON CONFLICT (index_name) DO NOTHING",
                    (index, to_json(embedder)),
                )
                cursor.execute(  # replaced rows are inserted anew: they become the newest
                    "DELETE FROM chunks WHERE index_name = %s AND chunk_id = ANY(%s)",
                    (index, [c.chunk_id for c in chunks]),
                )
                cursor.executemany(
                    f"INSERT INTO chunks (index_name, {_COLUMNS}, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)".encode(),
                    [
                        (
                            index,
                            c.chunk_id,
                            c.doc_id,
                            c.text,
                            c.embed_text,
                            c.start,
                            c.end,
                            Jsonb(list(c.heading_path)),
                            Jsonb(dict(c.metadata)),
                            row,
                        )
                        for c, row in zip(chunks, matrix, strict=True)
                    ],
                )
            self._dirty.add(index)

    async def delete_doc(self, index: str, doc_id: str) -> None:
        await asyncio.to_thread(self._delete_doc, index, doc_id)

    def _delete_doc(self, index: str, doc_id: str) -> None:
        with self._lock:
            self._begin()
            with self._db.transaction():
                removed = self._db.execute(
                    "DELETE FROM chunks WHERE index_name = %s AND doc_id = %s", (index, doc_id)
                ).rowcount
            if removed:
                self._dirty.add(index)

    async def search(
        self, index: str, vector: np.ndarray, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]:
        return await asyncio.to_thread(self._search, index, vector, k, flt)

    def _search(
        self, index: str, vector: np.ndarray, k: int, flt: Filter | None
    ) -> list[ScoredChunk]:
        with self._lock:
            fingerprint = self._fingerprint(index)
            if fingerprint is None:
                check_query(vector, len(vector) if np.ndim(vector) == 1 else 0, k)
                return []
            query = check_query(vector, fingerprint.dim, k)
            where, params = _conditions(flt)
            if not where and k <= _EF_SEARCH[1] and fingerprint.dim <= _HNSW_MAX_DIM:
                found = self._approximate(index, query, k, fingerprint.dim)
                if len(found) == k:
                    return found
                # fewer: a small index, or rows deleted since the last vacuum hid some
            return self._exact(index, query, k, where, params)

    def _approximate(self, index: str, query: np.ndarray, k: int, dim: int) -> list[ScoredChunk]:
        ef = min(max(_EF_SEARCH[0], 2 * k), _EF_SEARCH[1])
        # the index name and dimension are written into the statement, so that the planner can
        # match the partial index
        statement = sql.SQL(
            "SELECT {columns}, -((embedding::vector({dim})) <#> %s) AS score FROM chunks "
            "WHERE index_name = {index} ORDER BY (embedding::vector({dim})) <#> %s LIMIT %s"
        ).format(columns=sql.SQL(_COLUMNS), dim=sql.Literal(dim), index=sql.Literal(index))
        with self._db.transaction():
            self._db.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef)))
            rows = self._db.execute(statement, (query, query, k)).fetchall()
        return [ScoredChunk(_chunk(row), float(row[8]), "dense") for row in rows]

    def _exact(
        self,
        index: str,
        query: np.ndarray,
        k: int,
        where: Sequence[sql.SQL],
        params: Sequence[Any],
    ) -> list[ScoredChunk]:
        conditions = sql.SQL(" AND ").join([sql.SQL("index_name = %s"), *where])
        statement = sql.SQL(
            "SELECT {columns}, -(embedding <#> %s) AS score FROM chunks WHERE {conditions} "
            "ORDER BY score DESC, id LIMIT %s"
        ).format(columns=sql.SQL(_COLUMNS), conditions=conditions)
        rows = self._db.execute(statement, (query, index, *params, k)).fetchall()
        return [ScoredChunk(_chunk(row), float(row[8]), "dense") for row in rows]
