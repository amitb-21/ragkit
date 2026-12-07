"""Whatever happens to a folder, syncing it incrementally leaves what a fresh ingest would
(design 7.4: ingestion is idempotent and incremental)."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from ragkit.embed.fake import FakeEmbedder
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.ingest.loaders.markdown import MarkdownLoader
from ragkit.ingest.manifest import MemoryManifest
from ragkit.ingest.pipeline import IngestPipeline
from ragkit.stores.vector.memory_store import MemoryVectorStore
from ragkit.tokenize import WordTokenizer

INDEX = "docs@v1"
names = st.sampled_from(["a.md", "b.md", "sub/c.md"])
bodies = st.sampled_from(["", "one two three", "four five", "# T\n\nsix seven eight nine"])
# one step: write a file (a text) or delete it (None), and whether to sync afterwards
steps = st.lists(st.tuples(names, st.none() | bodies, st.booleans()), max_size=8)


def pipeline(store: MemoryVectorStore, manifest: MemoryManifest) -> IngestPipeline:
    chunker = StructureAwareChunker(tokenizer=WordTokenizer(), max_tokens=4, min_tokens=0)
    return IngestPipeline(chunker, FakeEmbedder(), store, manifest=manifest, batch_size=2)


async def contents(store: MemoryVectorStore) -> list[tuple[str, int, str]]:
    return sorted((c.doc_id, c.start, c.text) for c in await store.list_chunks(INDEX))


async def check(actions: list[tuple[str, str | None, bool]], root: Path) -> None:
    store, manifest = MemoryVectorStore(), MemoryManifest()
    for name, body, sync in actions:
        path = root / name
        if body is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        if sync:
            await pipeline(store, manifest).sync(INDEX, [root], [MarkdownLoader()])
    await pipeline(store, manifest).sync(INDEX, [root], [MarkdownLoader()])
    fresh = MemoryVectorStore()
    await pipeline(fresh, MemoryManifest()).sync(INDEX, [root], [MarkdownLoader()])
    assert await contents(store) == await contents(fresh)
    again = await pipeline(store, manifest).sync(INDEX, [root], [MarkdownLoader()])
    assert again.report.updated == 0 and again.report.deleted == []
    assert await contents(store) == await contents(fresh)


@settings(deadline=None, max_examples=60)
@given(steps)
def test_incremental_syncs_end_up_where_a_fresh_ingest_does(
    actions: list[tuple[str, str | None, bool]],
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(check(actions, Path(directory)))
