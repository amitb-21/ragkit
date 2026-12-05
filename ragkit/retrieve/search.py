"""Single-source search over a built index. Hybrid retrieval comes in step 2.4."""

from __future__ import annotations

from ragkit.models import Filter, ScoredChunk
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
