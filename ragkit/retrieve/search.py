"""Single-source search over a built index (hybrid retrieval is in ``hybrid.py``)."""

from __future__ import annotations

from ragkit.models import Filter, Query, ScoredChunk
from ragkit.ports import Embedder, KeywordIndex, VectorStore


async def rebuild_keyword_index(store: VectorStore, keyword: KeywordIndex, index: str) -> int:
    """Fill an empty in-memory keyword index from the chunks the vector store holds; returns how
    many. Called at start-up, so keyword search works in a process that did not ingest."""
    chunks = await store.list_chunks(index)
    await keyword.upsert(index, chunks)
    return len(chunks)


async def dense_search(
    store: VectorStore,
    embedder: Embedder,
    index: str,
    text: str,
    k: int,
    flt: Filter | None = None,
) -> list[ScoredChunk]:
    """Embed the question and search by vector, refusing an index built with another embedder."""
    await store.check_embedder(index, embedder.fingerprint)
    return await store.search(index, await embedder.embed_query(text), k, flt)


class DenseRetriever:
    """Vector search alone; ``query.collection`` names the index."""

    def __init__(self, embedder: Embedder, vectors: VectorStore) -> None:
        self.embedder = embedder
        self.vectors = vectors

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        return await dense_search(
            self.vectors, self.embedder, query.collection, query.text, k, query.filter
        )


class KeywordRetriever:
    """Keyword search alone; ``query.collection`` names the index."""

    def __init__(self, keywords: KeywordIndex) -> None:
        self.keywords = keywords

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        return await self.keywords.search(query.collection, query.text, k, query.filter)
