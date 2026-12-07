"""Retrieval over the configured stores, for any collection, following the index as it changes."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from dataclasses import dataclass, replace
from typing import Any

from ragkit.config import AppConfig
from ragkit.embed.factory import build_embedder
from ragkit.models import Query, ScoredChunk
from ragkit.ports import Embedder, KeywordIndex, Retriever
from ragkit.retrieve.hybrid import HybridRetriever
from ragkit.retrieve.search import DenseRetriever, KeywordRetriever
from ragkit.stores.factory import build_keyword_index, build_vector_store

_log = logging.getLogger(__name__)


async def _in_thread[T](work: Coroutine[Any, Any, T]) -> T:
    """Run store and index calls, which do their work synchronously, in a worker thread, so that
    the event loop keeps serving other requests meanwhile. They use threading locks, not loop
    objects, so a loop of their own is safe."""
    return await asyncio.to_thread(asyncio.run, work)


@dataclass(frozen=True)
class _Loaded:
    generation: int  # of the index when it was read, taken before reading
    retriever: Retriever


class CollectionRetriever:
    """``Query.collection`` is a collection name.

    A collection is loaded at its first question: its embedder, and a BM25 index rebuilt in memory
    from the stored chunks. Before every question the index generation is compared with the loaded
    one (design 17); when it moved, because another process ingested or deleted documents, the
    collection is reloaded in a worker thread, so other requests keep being served. The new state
    is built first and swapped in as a whole, so a question sees the old index or the new one,
    never a half-loaded one. A reload that fails leaves the old
    state in place and the next question tries again.
    """

    def __init__(self, config: AppConfig) -> None:
        if config.retrieval.query_transform is not None:
            raise ValueError("retrieval.query_transform is not built yet; set it to null")
        self._config = config
        self._store = build_vector_store(config)
        self._loaded: dict[str, _Loaded] = {}
        self._embedders: dict[str, Embedder] = {}
        self._building = asyncio.Lock()

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        # Security trimming arrives with access control; until then, never ignore who is asking.
        if query.principal_groups:
            raise ValueError("access control is not built yet (step 7.1); send no user groups")
        loaded = await self._current(query.collection)
        if loaded is None:
            return []
        index = self._config.index_name(query.collection)
        return await loaded.retriever.retrieve(replace(query, collection=index), k)

    async def aclose(self) -> None:
        """Close the store's connections (a database store holds a pool of them)."""
        close = getattr(self._store, "close", None)
        if close is not None:
            await asyncio.to_thread(close)

    async def check(self, collection: str) -> None:
        """Raises if the store cannot be reached."""
        await self._store.generation(self._config.index_name(collection))

    async def warm(self, collection: str) -> None:
        """Load a collection and run its embedder once, so that the first question is not the
        one that pays for starting the model (the run is off the event loop)."""
        loaded = await self._current(collection)
        if loaded is not None and "dense" in self._config.retrieval.sources:
            embedder = await self._embedder(collection)
            await _in_thread(embedder.embed_query("warm up"))

    async def _current(self, collection: str) -> _Loaded | None:
        index = self._config.index_name(collection)
        loaded = self._loaded.get(collection)
        generation = await self._store.generation(index)
        if loaded is not None and loaded.generation == generation:
            return loaded
        async with self._building:
            # Another question may have reloaded it, or it may have moved again, while we waited.
            generation = await self._store.generation(index)
            loaded = self._loaded.get(collection)
            if loaded is not None and loaded.generation == generation:
                return loaded
            fresh = await self._load(collection, index)
            if fresh is None:
                self._loaded.pop(collection, None)
                return None
            loaded = _Loaded(generation, fresh)
            self._loaded[collection] = loaded  # the swap
            return loaded

    async def _embedder(self, collection: str) -> Embedder:
        """Collections with the same embedder settings share one loaded model."""
        key = self._config.embedder_for(collection).model_dump_json()
        embedder = self._embedders.get(key)
        if embedder is None:
            embedder = await asyncio.to_thread(build_embedder, self._config, collection)
            self._embedders[key] = embedder
        return embedder

    async def _load(self, collection: str, index: str) -> Retriever | None:
        config, retrieval = self._config, self._config.retrieval
        await _in_thread(self._store.refresh(index))
        chunks = await _in_thread(self._store.list_chunks(index))
        if not chunks:
            _log.warning("the index %s holds no chunks; has it been ingested?", index)
            return None
        keywords: KeywordIndex | None = None
        if "bm25" in retrieval.sources:
            keywords = build_keyword_index(config)
            await _in_thread(keywords.upsert(index, chunks))
        if retrieval.sources == ("bm25",):
            assert keywords is not None
            return KeywordRetriever(keywords)
        embedder = await self._embedder(collection)
        if keywords is None:
            return DenseRetriever(embedder, self._store)
        return HybridRetriever(
            embedder,
            self._store,
            keywords,
            per_source_k=retrieval.per_source_k,
            rrf_k=retrieval.fusion.k,
        )
