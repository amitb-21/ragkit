"""The ingestion pipeline: file discovery, batching, saving and what a failure may not destroy."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from ragkit.embed.fake import FakeEmbedder
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.ingest.loaders.markdown import MarkdownLoader
from ragkit.ingest.loaders.plaintext import plaintext_document
from ragkit.ingest.pipeline import IngestPipeline, IngestReport, discover_files, read_documents
from ragkit.models import Chunk, EmbedderFingerprint
from ragkit.stores.index_meta import EmbedderMismatchError
from ragkit.stores.keyword.bm25 import Bm25Index
from ragkit.stores.vector.memory_store import MemoryVectorStore
from ragkit.tokenize import WordTokenizer

INDEX = "docs@v1"


class SpyStore(MemoryVectorStore):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    async def upsert(
        self,
        index: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        *,
        embedder: EmbedderFingerprint,
    ) -> None:
        self.events.append("upsert:" + ",".join(sorted({c.doc_id for c in chunks})))
        await super().upsert(index, chunks, vectors, embedder=embedder)

    async def save(self) -> None:
        self.events.append("save")
        await super().save()


class BrokenEmbedder(FakeEmbedder):
    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise RuntimeError("model crashed")


def chunker() -> StructureAwareChunker:
    return StructureAwareChunker(tokenizer=WordTokenizer(), max_tokens=100, min_tokens=0)


def doc(doc_id: str, text: str) -> object:
    return plaintext_document(doc_id, text)


async def texts_in(store: MemoryVectorStore) -> list[str]:
    return [c.text for c in await store.list_chunks(INDEX)]


async def test_save_is_called_after_each_batch() -> None:
    store = SpyStore()
    pipeline = IngestPipeline(chunker(), FakeEmbedder(), store, batch_size=2)
    docs = [plaintext_document(f"d{i}", f"text number {i}") for i in range(5)]
    report = await pipeline.ingest(INDEX, docs)
    assert store.events == ["upsert:d0,d1", "save", "upsert:d2,d3", "save", "upsert:d4", "save"]
    assert report == IngestReport(documents=5, chunks=5, batches=3, updated=5)


async def test_the_documents_are_read_lazily_one_batch_at_a_time() -> None:
    store = SpyStore()

    def docs():  # type: ignore[no-untyped-def]
        for i in range(3):
            store.events.append(f"read:d{i}")
            yield plaintext_document(f"d{i}", f"text {i}")

    await IngestPipeline(chunker(), FakeEmbedder(), store, batch_size=1).ingest(INDEX, docs())
    assert store.events.index("save") < store.events.index("read:d1")


async def test_both_indexes_receive_the_chunks() -> None:
    store, keyword = MemoryVectorStore(), Bm25Index()
    pipeline = IngestPipeline(chunker(), FakeEmbedder(), store, keyword)
    await pipeline.ingest(INDEX, [plaintext_document("d", "annual leave policy")])
    assert [r.chunk.doc_id for r in await keyword.search(INDEX, "leave", 5)] == ["d"]
    query = await FakeEmbedder().embed_query("leave")
    assert [r.chunk.doc_id for r in await store.search(INDEX, query, 5)] == ["d"]


async def test_ingesting_a_changed_document_replaces_its_chunks() -> None:
    store, keyword = MemoryVectorStore(), Bm25Index()
    pipeline = IngestPipeline(chunker(), FakeEmbedder(), store, keyword)
    await pipeline.ingest(INDEX, [plaintext_document("d", "old words"), doc("e", "other")])
    await pipeline.ingest(INDEX, [plaintext_document("d", "new words")])
    await pipeline.ingest(INDEX, [plaintext_document("d", "new words")])
    assert sorted(await texts_in(store)) == ["new words", "other"]
    assert await keyword.search(INDEX, "old", 5) == []
    assert keyword.stats(INDEX)["documents"] == 2


async def test_a_document_that_became_empty_loses_its_chunks() -> None:
    store, keyword = MemoryVectorStore(), Bm25Index()
    pipeline = IngestPipeline(chunker(), FakeEmbedder(), store, keyword)
    await pipeline.ingest(INDEX, [plaintext_document("d", "something")])
    report = await pipeline.ingest(INDEX, [plaintext_document("d", "")])
    assert report.chunks == 0
    assert await texts_in(store) == []
    assert await keyword.search(INDEX, "something", 5) == []


async def test_a_different_embedder_is_refused_before_anything_is_touched() -> None:
    store, keyword = MemoryVectorStore(), Bm25Index()
    await IngestPipeline(chunker(), FakeEmbedder(32), store, keyword).ingest(
        INDEX, [plaintext_document("d", "keep me")]
    )
    other = IngestPipeline(chunker(), BrokenEmbedder(64), store, keyword)  # would crash if used
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        await other.ingest(INDEX, [plaintext_document("d", "replacement")])
    assert await texts_in(store) == ["keep me"]
    assert len(await keyword.search(INDEX, "keep", 5)) == 1


async def test_an_embedding_failure_keeps_the_old_chunks() -> None:
    store = MemoryVectorStore()
    await IngestPipeline(chunker(), FakeEmbedder(), store).ingest(
        INDEX, [plaintext_document("d", "keep me")]
    )
    with pytest.raises(RuntimeError, match="model crashed"):
        await IngestPipeline(chunker(), BrokenEmbedder(), store).ingest(
            INDEX, [plaintext_document("d", "replacement")]
        )
    assert await texts_in(store) == ["keep me"]


async def test_a_repeated_document_id_in_a_batch_is_refused_before_deleting() -> None:
    store = MemoryVectorStore()
    pipeline = IngestPipeline(chunker(), FakeEmbedder(), store)
    await pipeline.ingest(INDEX, [plaintext_document("d", "keep me")])
    with pytest.raises(ValueError, match="'d' appears twice"):
        await pipeline.ingest(INDEX, [plaintext_document("d", "a"), plaintext_document("d", "b")])
    assert await texts_in(store) == ["keep me"]


def test_batch_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        IngestPipeline(chunker(), FakeEmbedder(), MemoryVectorStore(), batch_size=0)


def write(path: Path, text: str = "# T\n\nbody\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_discovery_walks_a_directory_in_order_and_reports_what_it_skips(tmp_path: Path) -> None:
    b = write(tmp_path / "b.md")
    a = write(tmp_path / "sub" / "a.md")
    other = write(tmp_path / "image.xyz")
    write(tmp_path / ".hidden.md")
    write(tmp_path / ".git" / "x.md")
    found = discover_files([tmp_path], [MarkdownLoader()])
    assert [f.path for f in found.files] == sorted([a, b])
    assert [f.doc_id for f in found.files] == ["b.md", "sub/a.md"]
    assert found.skipped == [other]


def test_a_file_named_twice_is_ingested_once(tmp_path: Path) -> None:
    a = write(tmp_path / "a.md")
    found = discover_files([a, tmp_path], [MarkdownLoader()])
    assert [f.path for f in found.files] == [a]


def test_a_named_file_no_loader_accepts_and_a_missing_path_are_errors(tmp_path: Path) -> None:
    other = write(tmp_path / "image.xyz")
    with pytest.raises(ValueError, match=r"no configured loader.*image\.xyz"):
        discover_files([other], [MarkdownLoader()])
    with pytest.raises(ValueError, match="not found"):
        discover_files([tmp_path / "nope"], [MarkdownLoader()])


def test_a_file_that_fails_to_load_is_recorded_and_the_rest_continue(tmp_path: Path) -> None:
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe\x00 not utf-8 \xff")
    write(tmp_path / "good.md")
    found = discover_files([tmp_path], [MarkdownLoader()])
    failures: list[tuple[Path, str]] = []
    docs = list(read_documents(found.files, failures))
    assert [d.doc_id for d in docs] == ["good.md"]
    assert docs[0].metadata["source"] == "good.md"
    assert [path for path, _ in failures] == [bad]
    assert "UTF-8" in failures[0][1]


def test_a_file_inside_a_named_directory_keeps_the_directory_relative_id(tmp_path: Path) -> None:
    a = write(tmp_path / "sub" / "a.md")
    for order in ([a, tmp_path], [tmp_path, a]):  # the order of the arguments does not matter
        found = discover_files(order, [MarkdownLoader()])
        assert [f.doc_id for f in found.files] == ["sub/a.md"]


def test_two_files_that_would_get_the_same_id_are_refused(tmp_path: Path) -> None:
    write(tmp_path / "one" / "README.md")
    write(tmp_path / "two" / "README.md")
    with pytest.raises(ValueError, match=r"same document ID 'README\.md'.*one.*two"):
        discover_files([tmp_path / "one", tmp_path / "two"], [MarkdownLoader()])
