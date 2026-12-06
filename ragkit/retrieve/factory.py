"""Retrieval over the configured stores, for any collection."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

from ragkit.config import AppConfig
from ragkit.embed.factory import build_embedder
from ragkit.models import Query, ScoredChunk
from ragkit.ports import Retriever, VectorStore
from ragkit.retrieve.hybrid import HybridRetriever
from ragkit.retrieve.search import DenseRetriever, KeywordRetriever
from ragkit.stores.factory import build_keyword_index, build_vector_store

_log = logging.getLogger(__name__)


class CollectionRetriever:
    """``Query.collection`` is a collection name. Each collection's retriever is built at its
    first question, with its own embedder and a BM25 index rebuilt in memory from the stored
    chunks; documents ingested after that are seen by a new process."""

    def __init__(self, config: AppConfig) -> None:
        if config.retrieval.query_transform is not None:
            raise ValueError("retrieval.query_transform is not built yet; set it to null")
        self._config = config
        self._store: VectorStore = build_vector_store(config)
        self._built: dict[str, Retriever] = {}
        self._building = asyncio.Lock()

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        # Security trimming arrives with access control; until then, never ignore who is asking.
        if query.principal_groups:
            raise ValueError("access control is not built yet (step 7.1); send no user groups")
        async with self._building:
            retriever = self._built.get(query.collection) or await self._build(query.collection)
        if retriever is None:
            return []
        index = self._config.index_name(query.collection)
        return await retriever.retrieve(replace(query, collection=index), k)

    async def _build(self, collection: str) -> Retriever | None:
        config = self._config
        index = config.index_name(collection)
        chunks = await self._store.list_chunks(index)
        if not chunks:
            _log.warning("the index %s holds no chunks; has it been ingested?", index)
            return None
        retrieval = config.retrieval
        retriever: Retriever
        if "bm25" in retrieval.sources:
            keywords = build_keyword_index(config)
            await keywords.upsert(index, chunks)
        if retrieval.sources == ("bm25",):
            retriever = KeywordRetriever(keywords)
        else:
            embedder = build_embedder(config, collection)
            if retrieval.sources == ("dense",):
                retriever = DenseRetriever(embedder, self._store)
            else:
                retriever = HybridRetriever(
                    embedder,
                    self._store,
                    keywords,
                    per_source_k=retrieval.per_source_k,
                    rrf_k=retrieval.fusion.k,
                )
        self._built[collection] = retriever
        return retriever
