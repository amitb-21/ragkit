"""A retriever that follows the index: it reloads a collection when its generation changes."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from ragkit.config import AppConfig, load_config
from ragkit.embed.factory import build_embedder
from ragkit.ingest import chunkers as _chunkers  # noqa: F401  (registers the chunkers)
from ragkit.ingest.pipeline import IngestPipeline
from ragkit.models import Document, Query
from ragkit.retrieve import factory as retrieve_factory
from ragkit.retrieve.factory import CollectionRetriever
from ragkit.stores.factory import build_keyword_index, build_vector_store
from ragkit.tokenize import WordTokenizer  # noqa: F401  (registers the "words" tokenizer)


def config_for(tmp_path: Path, sources: str = "[bm25, dense]") -> AppConfig:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { type: fixed, tokenizer: words, max_tokens: 80, min_tokens: 5 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        f"retrieval: {{ sources: {sources} }}\n",
        encoding="utf-8",
    )
    return load_config(path)


def doc(name: str, text: str) -> Document:
    return Document(name, f"# {name}\n\n{text}", title=name)


async def ingest(config: AppConfig, *documents: Document, delete: str | None = None) -> None:
    """What another process does: opens the store as the writer, changes it, saves."""
    from ragkit import registry

    store = build_vector_store(config, recover=True)
    if delete is not None:
        await store.delete_doc(config.index_name("demo"), delete)
        await store.save()
        return
    pipeline = IngestPipeline(
        registry.create("chunker", config.chunker_spec("demo")),
        build_embedder(config, "demo"),
        store,
        build_keyword_index(config),
    )
    await pipeline.ingest(config.index_name("demo"), documents)


async def found(retriever: CollectionRetriever, text: str) -> set[str]:
    return {r.chunk.doc_id for r in await retriever.retrieve(Query(text, "demo"), 50)}


@pytest.mark.parametrize("sources", ["[bm25]", "[dense]", "[bm25, dense]"])
async def test_a_document_ingested_after_start_is_found_by_the_next_query(
    tmp_path: Path, sources: str
) -> None:
    config = config_for(tmp_path, sources)
    await ingest(config, doc("old.md", "annual leave accrues monthly"))
    retriever = CollectionRetriever(config)
    assert "new.md" not in await found(retriever, "zeppelin hangar")
    await ingest(config, doc("new.md", "zeppelin hangar inspections happen yearly"))
    assert "new.md" in await found(retriever, "zeppelin hangar")


async def test_a_deleted_document_is_gone_from_the_next_query(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    await ingest(config, doc("a.md", "alpha text"), doc("b.md", "beta text"))
    retriever = CollectionRetriever(config)
    assert await found(retriever, "text") == {"a.md", "b.md"}
    await ingest(config, delete="a.md")
    assert await found(retriever, "text") == {"b.md"}


async def test_a_collection_ingested_after_the_first_empty_query_is_found(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    retriever = CollectionRetriever(config)
    assert await found(retriever, "anything") == set()
    await ingest(config, doc("a.md", "anything at all"))
    assert await found(retriever, "anything") == {"a.md"}


async def test_nothing_is_rebuilt_while_the_generation_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_for(tmp_path)
    await ingest(config, doc("a.md", "alpha text"))
    builds = 0
    original = retrieve_factory.build_keyword_index

    def counting(cfg: AppConfig) -> Any:
        nonlocal builds
        builds += 1
        return original(cfg)

    monkeypatch.setattr(retrieve_factory, "build_keyword_index", counting)
    retriever = CollectionRetriever(config)
    for _ in range(3):
        await found(retriever, "alpha")
    assert builds == 1
    await ingest(config, doc("b.md", "beta text"))
    await asyncio.gather(*(found(retriever, "alpha") for _ in range(8)))  # all at once
    assert builds == 2  # one reload, however many questions arrived with it


async def test_a_failed_reload_leaves_the_old_index_serving_and_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_for(tmp_path, "[bm25]")
    await ingest(config, doc("a.md", "alpha text"))
    retriever = CollectionRetriever(config)
    assert await found(retriever, "text") == {"a.md"}
    await ingest(config, doc("b.md", "beta text"))

    original = retrieve_factory.build_keyword_index

    def broken(cfg: AppConfig) -> Any:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(retrieve_factory, "build_keyword_index", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        await found(retriever, "text")
    monkeypatch.setattr(retrieve_factory, "build_keyword_index", original)
    assert await found(retriever, "text") == {"a.md", "b.md"}


async def test_a_question_does_not_wait_for_a_reload_of_another_collection_it_does_not_need(
    tmp_path: Path,
) -> None:
    config = config_for(tmp_path, "[bm25]")
    await ingest(config, doc("a.md", "alpha text"))
    retriever = CollectionRetriever(config)
    assert await found(retriever, "alpha") == {"a.md"}
    other = await retriever.retrieve(Query("alpha", "no-such-collection"), 5)
    assert other == []  # and the loaded collection is untouched
    assert await found(retriever, "alpha") == {"a.md"}


async def test_collections_with_the_same_embedder_settings_share_one_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_for(tmp_path, "[dense]")
    await ingest(config, doc("a.md", "alpha text"))
    built = 0
    original = retrieve_factory.build_embedder

    def counting(cfg: AppConfig, collection: str | None = None) -> Any:
        nonlocal built
        built += 1
        return original(cfg, collection)

    monkeypatch.setattr(retrieve_factory, "build_embedder", counting)
    retriever = CollectionRetriever(config)
    await found(retriever, "alpha")
    await retriever.warm("demo")
    assert built == 1


async def test_a_reload_does_not_stop_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever else the server does (a health check, another question) keeps being served while
    a collection is rebuilt, even if the rebuild itself is slow."""
    config = config_for(tmp_path, "[bm25]")
    await ingest(config, doc("a.md", "alpha text"))
    original = retrieve_factory.build_keyword_index

    def slow(cfg: AppConfig) -> Any:
        index = original(cfg)
        real = index.upsert

        async def blocking_upsert(name: str, chunks: Any) -> None:
            time.sleep(0.6)  # CPU-bound work that never yields to the loop
            await real(name, chunks)

        index.upsert = blocking_upsert
        return index

    monkeypatch.setattr(retrieve_factory, "build_keyword_index", slow)
    retriever = CollectionRetriever(config)
    gaps: list[float] = []
    stop = asyncio.Event()

    async def ticker() -> None:
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    watcher = asyncio.create_task(ticker())
    await asyncio.sleep(0.05)
    assert await found(retriever, "alpha") == {"a.md"}  # the first load is a rebuild too
    stop.set()
    await watcher
    assert max(gaps) < 0.25, f"the event loop was stopped for {max(gaps):.2f} s"
