"""The hybrid retriever: both searches at once, fused by rank (design 11.1)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

import numpy as np
import pytest

from ragkit import registry
from ragkit.embed.fake import FakeEmbedder
from ragkit.models import Chunk, Filter, Query, ScoredChunk
from ragkit.ports import Retriever
from ragkit.retrieve.hybrid import HybridRetriever
from ragkit.stores.index_meta import EmbedderMismatchError
from ragkit.stores.keyword.bm25 import Bm25Index
from ragkit.stores.vector.memory_store import MemoryVectorStore

INDEX = "docs@v1"


def chunk(chunk_id: str, text: str = "", team: str = "hr") -> Chunk:
    return Chunk(chunk_id, chunk_id, text or chunk_id, text or chunk_id, 0, 1, (), {"team": team})


class SlowStore(MemoryVectorStore):
    def __init__(self, delay: float, calls: list[tuple[int, Filter | None]]) -> None:
        super().__init__()
        self.delay, self.calls = delay, calls

    async def search(
        self, index: str, vector: np.ndarray, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]:
        self.calls.append((k, flt))
        await asyncio.sleep(self.delay)
        return [ScoredChunk(chunk("d"), 1.0, "dense")]


class SlowKeyword(Bm25Index):
    def __init__(self, delay: float, calls: list[tuple[int, Filter | None]]) -> None:
        super().__init__()
        self.delay, self.calls = delay, calls

    async def search(
        self, index: str, text: str, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]:
        self.calls.append((k, flt))
        await asyncio.sleep(self.delay)
        return [ScoredChunk(chunk("k"), 1.0, "keyword")]


async def test_both_searches_run_concurrently() -> None:
    calls: list[tuple[int, Filter | None]] = []
    retriever = HybridRetriever(FakeEmbedder(), SlowStore(0.5, calls), SlowKeyword(0.5, calls))
    started = time.perf_counter()
    results = await retriever.retrieve(Query("q", INDEX), 10)
    assert time.perf_counter() - started < 0.9  # about the slower one, not the sum (1.0)
    assert sorted(r.chunk.chunk_id for r in results) == ["d", "k"]


async def test_each_source_gets_per_source_k_and_the_filter() -> None:
    calls: list[tuple[int, Filter | None]] = []
    retriever = HybridRetriever(
        FakeEmbedder(), SlowStore(0, calls), SlowKeyword(0, calls), per_source_k=7
    )
    flt = Filter(equals={"team": "hr"})
    await retriever.retrieve(Query("q", INDEX, flt), 3)
    assert calls == [(7, flt), (7, flt)]


async def real_retriever(**options: object) -> HybridRetriever:
    embedder, store, keyword = FakeEmbedder(256), MemoryVectorStore(), Bm25Index()
    chunks = [
        chunk("leave", "annual leave carried over"),
        chunk("sick", "sick leave certificate"),
        chunk("pay", "salary paid monthly", team="finance"),
    ]
    vectors = await embedder.embed_documents([c.embed_text for c in chunks])
    await store.upsert(INDEX, chunks, vectors, embedder=embedder.fingerprint)
    await keyword.upsert(INDEX, chunks)
    return HybridRetriever(embedder, store, keyword, **options)  # type: ignore[arg-type]


async def test_results_are_fused_by_rank_and_cut_to_k() -> None:
    retriever = await real_retriever()
    results = await retriever.retrieve(Query("sick leave certificate", INDEX), 2)
    assert next(r.chunk.chunk_id for r in results) == "sick"
    assert len(results) == 2
    assert results[0].source == "rrf"
    assert results[0].score == pytest.approx(2 / 61)  # first in both lists
    narrow = Query("sick leave", INDEX, Filter(equals={"team": "finance"}))
    assert [r.chunk.chunk_id for r in await retriever.retrieve(narrow, 5)] == ["pay"]


class TwoWays:
    async def transform(self, question: str) -> list[str]:
        return ["annual leave carried over", "salary paid monthly"]


async def test_a_query_transformer_adds_a_ranking_for_each_text() -> None:
    retriever = await real_retriever(transformer=TwoWays())
    top = await retriever.retrieve(Query("anything", INDEX), 2)
    assert sorted(r.chunk.chunk_id for r in top) == ["leave", "pay"]


async def test_another_embedder_is_refused() -> None:
    retriever = await real_retriever()
    retriever.embedder = FakeEmbedder(64)
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        await retriever.retrieve(Query("q", INDEX), 3)


async def test_a_query_with_user_groups_is_refused_until_access_control_exists() -> None:
    retriever = await real_retriever()
    query = Query("leave", INDEX, principal_groups=frozenset({"hr"}))
    with pytest.raises(ValueError, match=r"access control.*7\.1"):
        await retriever.retrieve(query, 3)


def test_it_is_a_registered_retriever() -> None:
    parts: Sequence[object] = (FakeEmbedder(), MemoryVectorStore(), Bm25Index())
    made = registry.create(
        "retriever",
        {"type": "hybrid", "embedder": parts[0], "vectors": parts[1], "keywords": parts[2]},
    )
    assert isinstance(made, HybridRetriever)
    assert isinstance(made, Retriever)
    with pytest.raises(ValueError, match="per_source_k"):
        HybridRetriever(FakeEmbedder(), MemoryVectorStore(), Bm25Index(), per_source_k=0)
