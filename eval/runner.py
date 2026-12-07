"""Run a benchmark with a configuration and record what happened (design 13.5).

A run resolves and hashes the config, notes the git commit and index version, builds or reuses the
index, retrieves for every question of the split, writes the per-question outputs to
``<results>/<run_id>/outputs.jsonl`` and appends one summary row to ``<results>/runs.jsonl``. The
row is written last, so a run that fails leaves none. Retrieval is scored on documents (the best
chunk of each); ``eval.report`` compares runs.

Indexes: a keyword run chunks the corpus into the in-memory BM25 index, with no embedding. A dense
run keeps its index in the configured vector store under a name that includes a hash of the
chunker, the embedder and every document, so a change in any of them builds another index, and
marks it complete only when ingestion finished. A hybrid run uses both: the dense index is the
one a dense run would use, and BM25 is filled with the same chunks under the same name.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from eval.benchmarks.base import BenchmarkAdapter
from eval.metrics import (
    document_relevance,
    ndcg_at_k,
    ranked_documents,
    recall_at_k,
    reciprocal_rank,
)
from eval.schema import EvalItem, RunRecord
from eval.stats import bootstrap_ci
from ragkit import registry
from ragkit.config import AppConfig
from ragkit.embed.factory import build_embedder
from ragkit.ids import stable_id
from ragkit.ingest import chunkers as _chunkers  # noqa: F401  (registers the chunkers)
from ragkit.ingest.pipeline import IngestPipeline, IngestReport
from ragkit.models import Query, ScoredChunk
from ragkit.ports import Chunker, Embedder, KeywordIndex, Reranker, VectorStore
from ragkit.retrieve.hybrid import HybridRetriever
from ragkit.retrieve.rerank import build_reranker
from ragkit.stores.factory import build_keyword_index, build_vector_store, ingest_lock

DEPTH = 100  # documents ranked per question (Recall@100)
INDEX_BATCH = 512  # documents per save while building: saving rewrites the whole index file

METRICS: dict[str, Callable[[list[str], dict[str, int]], float]] = {
    "ndcg@10": lambda ranked, relevance: ndcg_at_k(ranked, relevance, 10),
    "mrr@10": lambda ranked, relevance: reciprocal_rank(ranked, relevance, 10),
    "recall@10": lambda ranked, relevance: recall_at_k(ranked, relevance, 10),
    "recall@100": lambda ranked, relevance: recall_at_k(ranked, relevance, 100),
}

Search = Callable[[str], Awaitable[list[ScoredChunk]]]  # question -> best chunk of each document
Progress = Callable[[str], None]


@dataclass(frozen=True)
class RunResult:
    record: RunRecord
    outputs_path: Path
    index_name: str | None  # None for a keyword run, which keeps nothing
    index_built: bool
    latency_ms: dict[str, float] = field(default_factory=dict)  # per question, see _latency


def git_revision(directory: Path | None = None) -> str:
    """The checked-out commit, with ``-dirty`` if code or configuration differs from it (results
    and documentation do not count); ``unknown`` outside a git repository."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=directory, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        changes = git(
            "status", "--porcelain", "--", ":/", ":(top,exclude)eval/results", ":(top,exclude)docs"
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head}-dirty" if changes else head


async def top_documents(
    search: Callable[[int], Awaitable[list[ScoredChunk]]], depth: int = DEPTH
) -> list[ScoredChunk]:
    """The best chunk of each of the ``depth`` best documents: ``search(k)`` is asked for more
    chunks until they cover that many documents or there are no more."""
    k = 2 * depth
    while True:
        results = await search(k)
        best = _best_per_document(results)
        if len(best) >= depth or len(results) < k:
            return best[:depth]
        k *= 2


def _best_per_document(results: list[ScoredChunk]) -> list[ScoredChunk]:
    best: dict[str, ScoredChunk] = {}
    for result in results:
        best.setdefault(result.chunk.doc_id, result)
    return list(best.values())


def _collection(adapter: BenchmarkAdapter) -> str:
    return f"bench-{adapter.name}"


def _chunker(config: AppConfig, adapter: BenchmarkAdapter) -> Chunker:
    chunker: Chunker = registry.create("chunker", config.chunker_spec(_collection(adapter)))
    return chunker


async def _keyword_index(
    adapter: BenchmarkAdapter, config: AppConfig, index: str, progress: Progress
) -> KeywordIndex:
    """The corpus, chunked, in a BM25 index in memory under the name ``index``."""
    chunker, keyword = _chunker(config, adapter), build_keyword_index(config)
    documents = 0
    for document in adapter.documents():
        await keyword.upsert(index, chunker.split(document))
        documents += 1
    progress(f"BM25 index in memory: {documents} documents")
    return keyword


async def dense_index(
    adapter: BenchmarkAdapter, config: AppConfig, progress: Progress
) -> tuple[VectorStore, Embedder, str, bool]:
    """Build or reuse the vector index; returns the store, the embedder, the index name and
    whether the index was built now."""
    collection = _collection(adapter)
    embedder = build_embedder(config, collection)
    fingerprint = embedder.fingerprint
    key = stable_id(
        json.dumps(config.chunker_spec(collection), sort_keys=True),
        repr(fingerprint),
        *(f"{d.doc_id}\n{d.content_hash}" for d in adapter.documents()),
    )
    index = config.index_name(f"{collection}-{key[:8]}")
    persistent = config.vector_store.type != "memory"
    kind = config.vector_store.type  # one index name can exist in more than one kind of store
    suffix = ".complete.json" if kind == "faiss" else f".{kind}.complete.json"
    marker = Path(config.vector_store.path) / f"{quote(index, safe='')}{suffix}"
    store = None
    if persistent and marker.is_file():
        reader = build_vector_store(config)
        expected = json.loads(marker.read_text(encoding="utf-8"))["chunks"]
        if len(await reader.list_chunks(index)) == expected:
            store = reader
            progress(f"reusing index {index} ({expected} chunks)")
    built = store is None
    if store is None:

        def report_progress(report: IngestReport) -> None:
            progress(f"indexing: {report.documents} documents, {report.chunks} chunks")

        with ingest_lock(config):
            marker.unlink(missing_ok=True)
            store = build_vector_store(config, recover=True)
            pipeline = IngestPipeline(
                _chunker(config, adapter), embedder, store, batch_size=INDEX_BATCH
            )
            report = await pipeline.ingest(index, adapter.documents(), progress=report_progress)
            if persistent:
                summary = {"documents": report.documents, "chunks": report.chunks}
                marker.parent.mkdir(parents=True, exist_ok=True)  # a database makes no files
                marker.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    await store.check_embedder(index, fingerprint)
    return store, embedder, index, built


def _bm25(keyword: KeywordIndex, index: str) -> Search:
    async def search(question: str) -> list[ScoredChunk]:
        return await top_documents(lambda k: keyword.search(index, question, k))

    return search


def _dense(store: VectorStore, embedder: Embedder, index: str) -> Search:
    async def search(question: str) -> list[ScoredChunk]:
        vector = await embedder.embed_query(question)
        return await top_documents(lambda k: store.search(index, vector, k))

    return search


def _hybrid(retriever: HybridRetriever, index: str) -> Search:
    """Documents ranked by their best fused chunk. How deep the sources go is the config's
    ``per_source_k``: fused scores depend on it, so it is not deepened on the fly."""

    async def search(question: str) -> list[ScoredChunk]:
        everything = 2 * retriever.per_source_k
        results = await retriever.retrieve(Query(question, index), everything)
        return _best_per_document(results)[:DEPTH]

    return search


async def _answer(
    item: EvalItem,
    search: Search,
    limit: asyncio.Semaphore,
    rerank: tuple[Reranker, int] | None = None,
) -> dict[str, Any]:
    """One question: retrieve, rerank the best ``candidates`` documents if asked, score, and
    describe the outcome (a line of ``outputs.jsonl``)."""
    timings: dict[str, float] = {}
    async with limit:
        started = time.perf_counter()
        results = await search(item.question)
        if rerank is not None and results:
            reranker, candidates = rerank
            asked = time.perf_counter()
            results = await reranker.rerank(item.question, results[:candidates], candidates)
            timings["rerank"] = 1000 * (time.perf_counter() - asked)
        timings["retrieval"] = 1000 * (time.perf_counter() - started)
    ranked = ranked_documents(results)
    relevance = document_relevance(item.evidence)
    # Questions with nothing relevant (unanswerable ones) have no retrieval score.
    metrics = (
        {name: metric(ranked, relevance) for name, metric in METRICS.items()} if relevance else {}
    )
    return {
        "id": item.id,
        "split": item.split,
        "question": item.question,
        "retrieved": [
            {"doc_id": r.chunk.doc_id, "chunk_id": r.chunk.chunk_id, "score": r.score}
            for r in results
        ],
        "metrics": metrics,
        "answer": None,
        "citations": [],
        "timings_ms": timings,
        "input_tokens": 0,
        "output_tokens": 0,
    }


def _latency(outputs: list[dict[str, Any]]) -> dict[str, float]:
    """Time per question in milliseconds: mean, median and 95th percentile of retrieval (with
    reranking, if any) and the mean of the rerank step. With several questions in flight at once
    these include waiting for each other: use ``--concurrency 1`` for the time of one question."""
    times = sorted(o["timings_ms"]["retrieval"] for o in outputs)
    summary = {
        "retrieval_mean": sum(times) / len(times),
        "retrieval_p50": times[len(times) // 2],
        "retrieval_p95": times[min(len(times) - 1, int(0.95 * len(times)))],
    }
    reranks = [o["timings_ms"]["rerank"] for o in outputs if "rerank" in o["timings_ms"]]
    if reranks:
        summary["rerank_mean"] = sum(reranks) / len(reranks)
    return summary


def new_run(results_dir: Path, stem: str) -> tuple[str, Path]:
    """A run ID nothing has used, and its new directory. Two runs can share a clock reading (on
    Windows the clock moves in steps of several milliseconds), so a number is added if needed."""
    run_id, number = stem, 1
    while True:
        try:
            (results_dir / run_id).mkdir(parents=True)
            return run_id, results_dir / run_id
        except FileExistsError:
            number += 1
            run_id = f"{stem}-{number}"


async def run_benchmark(
    adapter: BenchmarkAdapter,
    config: AppConfig,
    *,
    split: str,
    config_name: str,
    results_dir: Path = Path("eval/results"),
    git_commit: str | None = None,
    concurrency: int = 4,
    progress: Progress | None = None,
) -> RunResult:
    """Run the questions of ``split`` and record the results."""
    say: Progress = progress or (lambda message: None)
    sources = config.retrieval.sources
    if split not in ("dev", "test", "all"):
        raise ValueError(f"unknown split {split!r}; use dev, test or all")
    # Published numbers are for one retriever on a whole test set; nothing else may touch it.
    if split == "all" and len(sources) != 1:
        raise ValueError(
            "split 'all' is only a sanity check of a single retriever against its published "
            "number; use dev for comparisons and decisions"
        )
    retrieval = config.retrieval
    if retrieval.query_transform is not None:
        raise ValueError("retrieval.query_transform is not built yet; remove it for this run")
    if len(sources) > 1 and retrieval.fusion.type != "rrf":
        raise ValueError(f"unknown fusion {retrieval.fusion.type!r}; only rrf is built")
    # The one reranked number there is: the BEIR paper's "BM25+CE", BM25's top 100 reranked.
    published_rerank = tuple(sources) == ("bm25",) and retrieval.candidates == DEPTH
    if split == "all" and config.reranker.type != "none" and not published_rerank:
        raise ValueError(
            "split 'all' is only a sanity check of a single retriever against its published "
            "number; a reranker has one only on BM25's top 100 (sources: [bm25], "
            f"retrieval.candidates: {DEPTH}), use dev"
        )
    if split == "all":
        say(
            "warning: split 'all' includes the test questions; use it only as a sanity check "
            "against a published number, never to compare or decide"
        )
    commit = git_commit or git_revision()  # before the run, not after hours of indexing
    items = list(adapter.items(split))
    if not items:
        raise ValueError(f"{adapter.name} has no questions in split {split!r}")

    index_name: str | None = None
    built = False
    models: dict[str, str] = {}
    store: VectorStore | None = None
    embedder: Embedder | None = None
    if "dense" in sources:
        store, embedder, index_name, built = await dense_index(adapter, config, say)
        models["embedder"] = embedder.model_id
    keyword: KeywordIndex | None = None
    keyword_name = index_name or config.index_name(_collection(adapter))
    if "bm25" in sources:
        keyword = await _keyword_index(adapter, config, keyword_name, say)
        settings = config.keyword_index
        models["keyword"] = (
            f"{settings.type} k1={settings.k1} b={settings.b} analyzer={settings.analyzer}"
        )
    if store is not None and embedder is not None and keyword is not None:
        retriever = HybridRetriever(
            embedder, store, keyword, retrieval.per_source_k, retrieval.fusion.k
        )
        search = _hybrid(retriever, keyword_name)
    elif store is not None and embedder is not None:
        search = _dense(store, embedder, keyword_name)
    else:
        assert keyword is not None  # sources names at least one of the two
        search = _bm25(keyword, keyword_name)

    reranker = build_reranker(config.reranker)
    rerank = None if reranker is None else (reranker, retrieval.candidates)
    if reranker is not None:
        models["reranker"] = getattr(reranker, "model_id", config.reranker.type)
    say(f"searching {len(items)} questions")
    limit = asyncio.Semaphore(concurrency)
    outputs = await asyncio.gather(*(_answer(item, search, limit, rerank) for item in items))

    scored = [output["metrics"] for output in outputs if output["metrics"]]
    now = datetime.now(UTC)
    config_hash = config.config_hash()
    run_id, directory = new_run(
        results_dir, f"{now:%Y%m%dT%H%M%S%f}-{adapter.name}-{config_name}-{split}"
    )
    record = RunRecord.model_validate(
        {
            "run_id": run_id,
            "timestamp": now.isoformat(),
            "benchmark": adapter.name,
            "split": split,
            "config_name": config_name,
            "config_hash": config_hash,
            "git_commit": commit,
            "index_version": config.index_version,
            "model_ids": models,
            "n_questions": len(items),
            "metrics": {
                name: bootstrap_ci([m[name] for m in scored]) for name in METRICS if scored
            },
            "input_tokens": sum(o["input_tokens"] for o in outputs),
            "output_tokens": sum(o["output_tokens"] for o in outputs),
            "cost_usd": 0.0,  # retrieval only: no paid calls
        }
    )
    outputs_path = directory / "outputs.jsonl"
    with open(outputs_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in outputs)
    with open(results_dir / "runs.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.model_dump_json() + "\n")
    return RunResult(record, outputs_path, index_name, built, _latency(outputs))
