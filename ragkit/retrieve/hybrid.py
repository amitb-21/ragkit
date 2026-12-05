"""Hybrid retrieval (design 11.1): dense and keyword search at the same time, fused by rank."""

from __future__ import annotations

import asyncio

from ragkit.models import Filter, Query, ScoredChunk
from ragkit.ports import Embedder, KeywordIndex, QueryTransformer, VectorStore
from ragkit.registry import register
from ragkit.retrieve.fusion import rrf
from ragkit.retrieve.search import dense_search


@register("retriever", "hybrid")
class HybridRetriever:
    """``query.collection`` names the index in both stores. Each text (the question, or what the
    transformer makes of it) gives a dense and a keyword ranking of ``per_source_k`` chunks."""

    def __init__(
        self,
        embedder: Embedder,
        vectors: VectorStore,
        keywords: KeywordIndex,
        per_source_k: int = 50,
        rrf_k: int = 60,
        transformer: QueryTransformer | None = None,
    ) -> None:
        if per_source_k <= 0:
            raise ValueError(f"per_source_k must be positive, got {per_source_k}")
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}")
        self.embedder = embedder
        self.vectors = vectors
        self.keywords = keywords
        self.per_source_k = per_source_k
        self.rrf_k = rrf_k
        self.transformer = transformer

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        # Security trimming arrives with access control; until then, never ignore who is asking.
        if query.principal_groups:
            raise ValueError("access control is not built yet (step 7.1); send no user groups")
        texts = await self.transformer.transform(query.text) if self.transformer else [query.text]
        searches = []
        for text in texts:
            searches.append(self._dense(query.collection, text, query.filter))
            searches.append(
                self.keywords.search(query.collection, text, self.per_source_k, query.filter)
            )
        rankings = await asyncio.gather(*searches)
        return rrf(rankings, k=self.rrf_k)[: max(k, 0)]

    async def _dense(self, index: str, text: str, flt: Filter | None) -> list[ScoredChunk]:
        return await dense_search(self.vectors, self.embedder, index, text, self.per_source_k, flt)
