"""End to end with the fixture documents and the fake embedder: ingest, then search."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ragkit.cli import app
from ragkit.embed.fake import FakeEmbedder
from ragkit.ingest import chunkers as _chunkers  # noqa: F401
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.ingest.loaders import find_loader
from ragkit.ingest.pipeline import IngestPipeline, discover_files, read_documents
from ragkit.models import Chunk
from ragkit.retrieve.search import dense_search, rebuild_keyword_index
from ragkit.stores.index_meta import EmbedderMismatchError
from ragkit.stores.keyword.bm25 import Bm25Index
from ragkit.stores.vector.faiss_store import FaissVectorStore
from ragkit.tokenize import WordTokenizer

INDEX = "demo@v1"
QUERY = "hospitalised hospital discharge summary"  # words found only under Sick Leave


class CountingEmbedder(FakeEmbedder):
    queries = 0

    async def embed_query(self, text: str) -> np.ndarray:
        self.queries += 1
        return await super().embed_query(text)


async def ingest_fixtures(docs_dir: Path, store_dir: Path) -> Bm25Index:
    chunker = StructureAwareChunker(tokenizer=WordTokenizer(), max_tokens=120, min_tokens=0)
    keyword = Bm25Index()
    pipeline = IngestPipeline(
        chunker, FakeEmbedder(256), FaissVectorStore(path=store_dir), keyword, batch_size=2
    )
    loaders = [find_loader(f"x{ext}") for ext in (".md", ".html", ".pdf")]
    failures: list[tuple[Path, str]] = []
    report = await pipeline.ingest(
        INDEX, read_documents(discover_files([docs_dir], loaders).files, failures)
    )
    assert failures == []
    assert report.documents == 4
    return keyword


def heading(results: Sequence[object]) -> tuple[str, ...]:
    return results[0].chunk.heading_path  # type: ignore[attr-defined, no-any-return]


async def test_bm25_and_dense_put_the_matching_section_first_after_a_restart(
    docs_dir: Path, tmp_path: Path
) -> None:
    await ingest_fixtures(docs_dir, tmp_path / "idx")
    store = FaissVectorStore(path=tmp_path / "idx")  # a new process: only the files remain
    keyword = Bm25Index()
    count = await rebuild_keyword_index(store, keyword, INDEX)
    assert count == len(await store.list_chunks(INDEX)) > 4
    for results in (
        await keyword.search(INDEX, QUERY, 3),
        await dense_search(store, FakeEmbedder(256), INDEX, QUERY, 3),
    ):
        assert heading(results) == ("Leave Policy", "Sick Leave")
        assert results[0].chunk.doc_id.endswith("handbook.md")


async def test_the_rebuilt_keyword_index_scores_like_the_one_built_during_ingestion(
    docs_dir: Path, tmp_path: Path
) -> None:
    original = await ingest_fixtures(docs_dir, tmp_path / "idx")
    rebuilt = Bm25Index()
    store = FaissVectorStore(path=tmp_path / "idx")
    await rebuild_keyword_index(store, rebuilt, INDEX)
    await rebuild_keyword_index(store, rebuilt, INDEX)  # twice changes nothing
    assert rebuilt.stats(INDEX) == original.stats(INDEX)
    for query in (QUERY, "leave", "remote work approval", "expenses receipts"):
        expected = await original.search(INDEX, query, 20)
        got = await rebuilt.search(INDEX, query, 20)
        assert [(r.chunk, r.score) for r in got] == [(r.chunk, r.score) for r in expected]


async def test_a_query_with_a_different_embedder_is_refused_before_it_is_embedded(
    docs_dir: Path, tmp_path: Path
) -> None:
    await ingest_fixtures(docs_dir, tmp_path / "idx")
    other = CountingEmbedder(64)
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        await dense_search(FaissVectorStore(path=tmp_path / "idx"), other, INDEX, QUERY, 3)
    assert other.queries == 0


# --- the command line ----------------------------------------------------------------------


def config_file(tmp_path: Path, dim: int = 256) -> str:
    path = tmp_path / f"cfg{dim}.yaml"
    path.write_text(
        "chunker: { tokenizer: words, max_tokens: 120, min_tokens: 0 }\n"
        f"embedder: {{ type: fake, model: fake, dim: {dim}, cache_path: null }}\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'idx').as_posix()}' }}\n",
        encoding="utf-8",
    )
    return str(path)


def run(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, list(args))
    return result.exit_code, result.output


def test_cli_ingest_then_search_in_both_modes(docs_dir: Path, tmp_path: Path) -> None:
    config = config_file(tmp_path)
    code, out = run("ingest", str(docs_dir), "--collection", "demo", "--config", config)
    assert code == 0, out
    assert "demo@v1" in out
    assert "4 documents" in out
    for mode in ("bm25", "dense"):
        code, out = run("search", QUERY, "--collection", "demo", "--mode", mode, "--config", config)
        assert code == 0, out
        (first,) = [line for line in out.splitlines() if line.startswith("1. ")]
        assert "Leave Policy > Sick Leave" in first
        assert "score=" in first
        assert "handbook.md" in first


def test_cli_search_limits_results(docs_dir: Path, tmp_path: Path) -> None:
    config = config_file(tmp_path)
    run("ingest", str(docs_dir), "--collection", "demo", "--config", config)
    code, out = run("search", "leave", "--collection", "demo", "--k", "1", "--config", config)
    assert code == 0, out
    assert "1. " in out
    assert "2. " not in out


def test_cli_refuses_a_changed_embedder_with_a_reindex_message(
    docs_dir: Path, tmp_path: Path
) -> None:
    run("ingest", str(docs_dir), "--collection", "demo", "--config", config_file(tmp_path))
    changed = config_file(tmp_path, dim=64)
    for args in (("search", QUERY, "--mode", "dense"), ("ingest", str(docs_dir))):
        code, out = run(*args, "--collection", "demo", "--config", changed)
        assert code == 1, out
        assert "re-index" in out
        assert "Traceback" not in out


def test_cli_search_of_a_collection_that_was_never_ingested_says_so(tmp_path: Path) -> None:
    for mode in ("bm25", "dense"):
        code, out = run(
            "search", "x", "--collection", "nope", "--mode", mode, "--config", config_file(tmp_path)
        )
        assert code == 0, out
        assert "no results" in out
        assert "nope@v1" in out


def test_cli_ingest_reports_failed_files_and_exits_non_zero(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "good.md").write_text("# Good\n\nfine text\n", encoding="utf-8")
    (source / "bad.md").write_bytes(b"\xff\xfe\xff")
    (source / "skip.xyz").write_text("?", encoding="utf-8")
    code, out = run("ingest", str(source), "--config", config_file(tmp_path))
    assert code == 1, out
    assert "1 documents" in out
    assert "failed" in out and "bad.md" in out
    assert "skipped" in out and "skip.xyz" in out


def test_cli_warns_that_the_memory_store_keeps_nothing(docs_dir: Path, tmp_path: Path) -> None:
    path = tmp_path / "mem.yaml"
    path.write_text(
        "chunker: { tokenizer: words }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        "vector_store: { type: memory }\n",
        encoding="utf-8",
    )
    code, out = run("ingest", str(docs_dir), "--config", str(path))
    assert code == 0, out
    assert "warning" in out and "memory" in out


async def unsaved_chunk(store: FaissVectorStore, index: str) -> Chunk:
    """Add a chunk the way a running ingest does, without saving yet."""
    chunk = Chunk("late", "late.md", "hospital words", "hospital words", 0, 14, (), {})
    embedder = FakeEmbedder(256)
    vectors = await embedder.embed_documents([chunk.embed_text])
    await store.upsert(index, [chunk], vectors, embedder=embedder.fingerprint)
    return chunk


async def test_cli_search_during_an_unsaved_ingest_loses_no_chunks(
    docs_dir: Path, tmp_path: Path
) -> None:
    config = config_file(tmp_path)
    code, out = await asyncio.to_thread(
        run, "ingest", str(docs_dir), "--collection", "demo", "--config", config
    )
    assert code == 0, out
    writer = FaissVectorStore(path=tmp_path / "idx", recover=True)
    before = await writer.list_chunks(INDEX)
    chunk = await unsaved_chunk(writer, INDEX)
    for mode in ("bm25", "dense"):
        code, out = await asyncio.to_thread(
            run, "search", QUERY, "--collection", "demo", "--mode", mode, "--config", config
        )
        assert code == 0, out
    await writer.save()
    after = FaissVectorStore(path=tmp_path / "idx")
    assert await after.list_chunks(INDEX) == [*before, chunk]
    found = await after.search(INDEX, await FakeEmbedder(256).embed_query("hospital words"), 99)
    assert len(found) == len(before) + 1


async def test_cli_ingest_cleans_up_after_a_crashed_ingest(docs_dir: Path, tmp_path: Path) -> None:
    config = config_file(tmp_path)
    args = ("ingest", str(docs_dir), "--collection", "demo", "--config", config)
    assert (await asyncio.to_thread(run, *args))[0] == 0
    await unsaved_chunk(FaissVectorStore(path=tmp_path / "idx"), INDEX)  # then it "crashed"
    assert (await asyncio.to_thread(run, *args))[0] == 0
    left = await FaissVectorStore(path=tmp_path / "idx").list_chunks(INDEX)
    assert "late" not in {c.chunk_id for c in left}


# --- document IDs ---------------------------------------------------------------------------


def stored_ids(tmp_path: Path) -> tuple[list[str], list[str]]:
    chunks = asyncio.run(FaissVectorStore(path=tmp_path / "idx").list_chunks(INDEX))
    assert all(c.metadata["source"] == c.doc_id for c in chunks)
    return sorted({c.doc_id for c in chunks}), sorted(c.chunk_id for c in chunks)


def test_relative_and_absolute_paths_give_the_same_document_ids(
    docs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_file(tmp_path)
    source = tmp_path / "src"
    (source / "hr").mkdir(parents=True)
    shutil.copy(docs_dir / "handbook.md", source / "hr" / "handbook.md")
    shutil.copy(docs_dir / "expenses.pdf", source / "expenses.pdf")
    shutil.copy(docs_dir / "remote-work.html", source / "remote-work.html")
    monkeypatch.chdir(tmp_path)

    snapshots = []
    for spelled in ("src", str(source.resolve()), "./src/", "src/hr/../../src"):
        code, out = run("ingest", spelled, "--collection", "demo", "--config", config)
        assert code == 0, out
        snapshots.append(stored_ids(tmp_path))
    assert snapshots[0][0] == ["expenses.pdf", "hr/handbook.md", "remote-work.html"]
    assert all(snapshot == snapshots[0] for snapshot in snapshots)  # nothing stored twice

    monkeypatch.chdir(source)
    code, out = run("ingest", ".", "--collection", "demo", "--config", config)
    assert code == 0, out
    assert stored_ids(tmp_path) == snapshots[0]


def test_a_single_file_is_identified_by_its_name(
    docs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_file(tmp_path)
    shutil.copy(docs_dir / "handbook.md", tmp_path / "handbook.md")
    monkeypatch.chdir(tmp_path)
    for spelled in ("handbook.md", str(tmp_path / "handbook.md")):
        code, out = run("ingest", spelled, "--collection", "demo", "--config", config)
        assert code == 0, out
    assert stored_ids(tmp_path)[0] == ["handbook.md"]
