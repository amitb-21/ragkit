"""Command-line interface. Commands are added step by step (see docs/IMPLEMENTATION_PLAN.md)."""

from __future__ import annotations

import asyncio
import contextlib
import math
import sys
import time
import uuid
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from ragkit import registry
from ragkit.config import AppConfig, load_runtime_config
from ragkit.embed.factory import build_embedder
from ragkit.generate.llm.base import BaseLLMClient, LLMError, MeteredCompletion, Usage
from ragkit.generate.llm.factory import build_llm
from ragkit.generate.llm.openai_compat import OpenAICompatibleClient
from ragkit.ingest import chunkers as _chunkers  # noqa: F401  (registers the chunkers)
from ragkit.ingest.loaders import load_path
from ragkit.ingest.pipeline import IngestPipeline, discover_files
from ragkit.models import Answer, Chunk, Completion, Document, Message, Query, ScoredChunk
from ragkit.pipeline import RAGPipeline
from ragkit.ports import Chunker, LLMClient, Loader
from ragkit.retrieve.search import dense_search, rebuild_keyword_index
from ragkit.stores.factory import (
    build_keyword_index,
    build_manifest,
    build_vector_store,
    ingest_lock,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="ragkit command line.",
    pretty_exceptions_show_locals=False,  # a traceback must never print a key
)


def _config(path: str | Path | None = None) -> AppConfig:
    """The configuration for a command: YAML, ``.env`` in the working directory (or the file
    ``RAGKIT_ENV_FILE`` names; empty for none) and the environment."""
    return load_runtime_config(path)


@app.callback()
def main() -> None:
    """ragkit command line."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def _snippet(text: str, width: int = 70) -> str:
    flat = " / ".join(part for part in text.split("\n") if part.strip())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _print_tree(doc: Document) -> None:
    typer.echo(doc.doc_id)
    typer.echo(f"  title: {doc.title!r}   chars: {len(doc.text)}   hash: {doc.content_hash[:12]}")
    typer.echo(f"  metadata: {dict(doc.metadata)}")
    for section in doc.sections:
        label = " > ".join(section.heading_path) or "(no heading)"
        typer.echo(
            f"  section: {label} [{section.start}:{section.end}] ({len(section.blocks)} blocks)"
        )
        for block in section.blocks:
            extra = f" header={block.header!r}" if block.header else ""
            snippet = _snippet(doc.text[block.start : block.end])
            typer.echo(f"    - {block.kind} [{block.start}:{block.end}]{extra} {snippet!r}")


@app.command("debug-load")
def debug_load(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="File to load.")],
) -> None:
    """Load a document and print its sections and blocks as a tree."""
    try:
        for doc in load_path(path):
            _print_tree(doc)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


_FLAGS = ("hard_split", "repeated_prefix", "oversize_unit", "oversize_unit_split")


def _print_chunk(index: int, chunk: Chunk) -> None:
    meta = chunk.metadata
    parts = [f"#{index}", f"tokens={meta['tokens']}"]
    if meta.get("overlap_tokens"):
        parts.append(f"overlap={meta['overlap_tokens']}")
    parts.append(f"path={' > '.join(chunk.heading_path)!r}")
    parts.append(f"span=[{chunk.start}:{chunk.end}]")
    if "pages" in meta:
        parts.append(f"pages={meta['pages']}")
    flags = [flag for flag in _FLAGS if meta.get(flag)]
    if flags:
        parts.append(f"flags={flags}")
    typer.echo("  " + " ".join(parts) + f" {_snippet(chunk.text, 60)!r}")


@app.command("debug-chunk")
def debug_chunk(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="File to chunk.")],
    chunker: Annotated[
        str, typer.Option("--chunker", help="Chunker type: structure-aware or fixed.")
    ] = "structure-aware",
    max_tokens: Annotated[int | None, typer.Option("--max-tokens")] = None,
    min_tokens: Annotated[int | None, typer.Option("--min-tokens")] = None,
    tokenizer: Annotated[
        str | None,
        typer.Option(
            "--tokenizer", help="Token counter (default: the config's; 'words' is offline)."
        ),
    ] = None,
) -> None:
    """Load a document, chunk it, and print every chunk with its token count and heading path."""
    try:
        spec = _config().chunker_spec()
        spec["type"] = chunker
        if max_tokens is not None:
            spec["max_tokens"] = max_tokens
        if min_tokens is not None:
            spec["min_tokens"] = min_tokens
        if tokenizer is not None:
            spec["tokenizer"] = tokenizer
        built: Chunker = registry.create("chunker", spec)
        for doc in load_path(path):
            chunks = built.split(doc)
            typer.echo(
                f"{doc.doc_id}  chunker={chunker} tokenizer={spec['tokenizer']} "
                f"max_tokens={spec['max_tokens']} chunks={len(chunks)}"
            )
            for index, chunk in enumerate(chunks):
                _print_chunk(index, chunk)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", help="YAML configuration (default: built-in settings and env)."),
]
CollectionOption = Annotated[
    str | None, typer.Option("--collection", help="Collection (default: the config's).")
]


class SearchMode(StrEnum):
    dense = "dense"
    bm25 = "bm25"


async def _ingest(
    config: AppConfig, collection: str, paths: list[Path], prune_missing: bool
) -> int:
    """Ingest ``paths``; returns the process exit code."""
    loaders: list[Loader] = [
        registry.create("loader", {"type": loader.type}) for loader in config.loaders
    ]
    # a bad path is refused before any model is loaded
    discover_files([p for p in paths if p.exists() or not prune_missing], loaders)
    if config.vector_store.type == "memory":
        typer.echo(
            "warning: the memory vector store keeps nothing after this command ends", err=True
        )
    # Locked before the store is opened: opening it as the writer deletes crash leftovers.
    with ingest_lock(config):
        pipeline = IngestPipeline(
            registry.create("chunker", config.chunker_spec(collection)),
            build_embedder(config, collection),
            build_vector_store(config, recover=True),  # this process is the writer
            build_keyword_index(config),
            manifest=build_manifest(config),
        )
        index = config.index_name(collection)
        done = await pipeline.sync(index, paths, loaders, prune_missing=prune_missing)
    for path in done.skipped:
        typer.echo(f"skipped (no loader): {path.as_posix()}")
    for path, reason in done.failures:
        typer.echo(f"failed: {path.as_posix()}: {reason}", err=True)
    report = done.report
    for doc_id in report.deleted:
        typer.echo(f"removed: {doc_id}")
    if done.untracked:
        typer.echo(
            f"note: {done.untracked} documents in {index} are not in the manifest (ingested "
            "before it existed); they are never removed automatically"
        )
    typer.echo(
        f"ingested {report.documents} documents into {index}: {report.updated} new or changed, "
        f"{report.unchanged} unchanged, {len(report.deleted)} removed; {report.chunks} chunks "
        "written"
    )
    return 1 if done.failures else 0


@app.command()
def migrate(config: ConfigOption = None) -> None:
    """Create or update the database tables (pgvector), before the service starts."""
    try:
        loaded = _config(config)
        kind = loaded.vector_store.type
        if kind != "pgvector":
            typer.echo(f"nothing to migrate: the {kind} store has no database")
            return
        store = build_vector_store(loaded)  # opening it applies the migrations
        close = getattr(store, "close", None)
        if close is not None:
            close()
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("the database is up to date")


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(help="Files or directories to ingest.")],
    collection: CollectionOption = None,
    config: ConfigOption = None,
    prune_missing: Annotated[
        bool,
        typer.Option(
            "--prune-missing",
            help="Remove the documents of a path that was ingested before and no longer exists.",
        ),
    ] = False,
) -> None:
    """Load, chunk, embed and index documents."""
    try:
        loaded = _config(config)
        code = asyncio.run(_ingest(loaded, collection or loaded.collection, paths, prune_missing))
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=code)


async def _search(
    config: AppConfig, collection: str, question: str, mode: SearchMode, k: int
) -> list[ScoredChunk]:
    index = config.index_name(collection)
    store = build_vector_store(config)
    if mode is SearchMode.bm25:
        keyword = build_keyword_index(config)
        await rebuild_keyword_index(store, keyword, index)
        return await keyword.search(index, question, k)
    return await dense_search(store, build_embedder(config, collection), index, question, k)


def _print_result(rank: int, result: ScoredChunk) -> None:
    chunk = result.chunk
    path = " > ".join(chunk.heading_path) or "(no heading)"
    typer.echo(f"{rank}. score={result.score:.4f}  {path}  [{chunk.doc_id}]")
    typer.echo(f"   {_snippet(chunk.text, 100)}")


@app.command()
def search(
    question: Annotated[str, typer.Argument(help="What to search for.")],
    collection: CollectionOption = None,
    mode: Annotated[SearchMode, typer.Option("--mode")] = SearchMode.dense,
    k: Annotated[int, typer.Option("--k", min=1, help="Number of chunks to show.")] = 5,
    config: ConfigOption = None,
) -> None:
    """Print the best chunks for a question, with heading path and score."""
    try:
        loaded = _config(config)
        name = collection or loaded.collection
        results = asyncio.run(_search(loaded, name, question, mode, k))
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not results:
        typer.echo(f"no results in {loaded.index_name(name)} (has it been ingested?)")
    for rank, result in enumerate(results, start=1):
        _print_result(rank, result)


async def _ask(config: AppConfig, query: Query) -> Answer:
    pipeline = RAGPipeline.from_config(config)
    try:
        return await pipeline.answer(query)
    finally:
        await pipeline.aclose()


def _print_answer(answer: Answer) -> None:
    typer.echo(answer.text)
    if answer.citations:
        typer.echo("")
    for cited in answer.citations:
        where = " > ".join(part for part in (cited.title, cited.section) if part)
        typer.echo(f"[{cited.n}] {where}  [{cited.doc_id} chars {cited.start}-{cited.end}]")
    if answer.verification is not None:
        doubted = [text for text, _, supported in answer.verification.sentences if not supported]
        if doubted:
            typer.echo("")
            typer.echo("not supported by the sources:")
            for text in doubted:
                typer.echo(f"- {text}")
    typer.echo("")
    typer.echo(f"status: {answer.status}   trace: {answer.trace_id[:12]}")
    timings = ", ".join(f"{name} {ms:.0f}" for name, ms in answer.timings_ms.items())
    typer.echo(f"timings (ms): {timings}")
    if "input_tokens" not in answer.usage:
        typer.echo("tokens: none (no LLM call)")
        return
    cost = answer.usage.get("cost_usd")
    typer.echo(
        f"tokens: input {answer.usage['input_tokens']:.0f}, "
        f"output {answer.usage['output_tokens']:.0f}   "
        f"cost: {'unknown' if cost is None else f'${cost:.6f}'}"
    )


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    collection: CollectionOption = None,
    config: ConfigOption = None,
) -> None:
    """Answer a question from a collection, with citations (calls the configured LLM)."""
    try:
        loaded = _config(config)
        name = collection or loaded.collection
        answer = asyncio.run(_ask(loaded, Query(question, name)))
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _print_answer(answer)
    if "generate" not in answer.timings_ms:
        typer.echo(
            f"nothing was retrieved from {loaded.index_name(name)} (has it been ingested?)",
            err=True,
        )


async def _chat(config: AppConfig, name: str, session: str) -> None:
    pipeline = RAGPipeline.from_config(config)
    try:
        typer.echo(f"collection: {config.index_name(name)}   session: {session}")
        typer.echo("Ask a question; follow-ups are understood. /exit or an empty input line ends.")
        while True:
            typer.echo("you> ", nl=False)
            line = sys.stdin.readline()
            if not line or line.strip() in ("/exit", "/quit"):
                return
            if not line.strip():
                continue
            try:
                answer = await pipeline.answer(
                    Query(line.strip(), name), session_id=session, user_id="local"
                )
            except (ValueError, LLMError) as exc:
                typer.echo(f"error: {exc}", err=True)
                continue
            if answer.standalone_question:
                typer.echo(f"rewritten: {answer.standalone_question}")
            _print_answer(answer)
            if "generate" not in answer.timings_ms:
                typer.echo(
                    f"nothing was retrieved from {config.index_name(name)} (has it been ingested?)",
                    err=True,
                )
    finally:
        await pipeline.aclose()


@app.command()
def chat(
    collection: CollectionOption = None,
    config: ConfigOption = None,
    session: Annotated[
        str | None, typer.Option("--session", help="Continue this session (default: a new one).")
    ] = None,
) -> None:
    """Talk to a collection: follow-up questions are rewritten using the conversation."""
    try:
        loaded = _config(config)
        if not loaded.conversation.enabled:
            raise ValueError("conversations are switched off (conversation.enabled)")
        asyncio.run(
            _chat(loaded, collection or loaded.collection, session or uuid.uuid4().hex[:12])
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


bench = typer.Typer(no_args_is_help=True, help="Public benchmarks.")
app.add_typer(bench, name="bench")


@bench.command("prepare")
def bench_prepare(
    name: Annotated[str, typer.Argument(help="Benchmark, for example beir-scifact.")],
    data_dir: Annotated[
        Path, typer.Option("--data-dir", help="Where datasets are kept (git-ignored).")
    ] = Path("data/benchmarks"),
    config: ConfigOption = None,
) -> None:
    """Download a benchmark, convert it, and freeze or verify its dev/test split."""
    from eval.benchmarks import beir, mtrag, multihop_rag  # needs the 'eval' extra

    try:
        splits_dir = Path(_config(config).eval.splits_dir)
        if name == multihop_rag.NAME:
            _print_multihop_prepare(multihop_rag.prepare(data_dir, splits_dir))
            return
        if name == mtrag.NAME:
            _print_mtrag_prepare(mtrag.prepare(data_dir, splits_dir))
            return
        report = beir.prepare(name, data_dir, splits_dir)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    state = "downloaded" if report.downloaded else "already downloaded"
    typer.echo(
        f"{report.name} ({report.source['repo']} @ {report.source['revision'][:7]}, {state})"
    )
    typer.echo(f"documents: {report.documents} ({report.empty_documents} with no text)")
    typer.echo(
        f"queries: {report.queries} with a relevant document "
        f"({report.queries_without_relevant} judged queries without one left out)"
    )
    if report.judged_documents_missing:
        typer.echo(
            f"warning: {report.judged_documents_missing} documents judged relevant are not in "
            "the corpus",
            err=True,
        )
    typer.echo(f"dev: {report.dev}   test: {report.test}")
    action = "created" if report.split_created else "unchanged"
    typer.echo(f"split file: {report.split_path.as_posix()} ({action})")


def _print_mtrag_prepare(report: Any) -> None:
    state = "downloaded" if report.downloaded else "already downloaded"
    typer.echo(
        f"{report.name} ({report.source['repo']} @ {report.source['revision'][:7]}, {state})"
    )
    typer.echo(f"{report.conversations} conversations, {report.tasks} tasks")
    for domain, count in report.per_domain.items():
        typer.echo(f"  {domain}: {count} tasks, {report.passages[domain]} passages")
    for kind, count in report.per_answerability.items():
        typer.echo(f"  {kind.lower()}: {count}")
    typer.echo(f"first turns: {report.first_turns}   later turns: {report.later_turns}")
    if report.judged_missing:
        typer.echo(
            f"warning: {report.judged_missing} judged passages are not in their corpus", err=True
        )
    typer.echo(
        f"dev: {report.dev} conversations   test: {report.test} conversations "
        "(whole conversations, stratified by domain)"
    )
    action = "created" if report.split_created else "unchanged"
    typer.echo(f"split file: {report.split_path.as_posix()} ({action})")


def _print_multihop_prepare(report: Any) -> None:
    state = "downloaded" if report.downloaded else "already downloaded"
    typer.echo(
        f"{report.name} ({report.source['repo']} @ {report.source['revision'][:7]}, {state})"
    )
    typer.echo(f"{report.documents} documents, {report.queries} queries, {report.facts} gold facts")
    for kind, count in report.per_type.items():
        typer.echo(f"  {kind}: {count}")
    if report.facts_not_found:
        typer.echo(
            f"warning: {report.facts_not_found} gold facts are not found verbatim in their article",
            err=True,
        )
    typer.echo(f"dev: {report.dev}   test: {report.test}   (stratified by question type)")
    action = "created" if report.split_created else "unchanged"
    typer.echo(f"split file: {report.split_path.as_posix()} ({action})")


def _bench_end_to_end(
    name: str,
    loaded: AppConfig,
    config: Path,
    split: str,
    data_dir: Path,
    results_dir: Path,
    limit: int | None,
    estimate: bool,
    retry_of: str | None = None,
    concurrency: int = 4,
) -> None:
    from eval import e2e
    from eval.benchmarks import mtrag, multihop_rag

    splits = Path(loaded.eval.splits_dir)
    adapter = (mtrag if name == mtrag.NAME else multihop_rag).adapter_for(data_dir, splits)
    say = lambda message: typer.echo(message, err=True)  # noqa: E731
    if estimate:
        guess = asyncio.run(
            e2e.estimate_cost(adapter, loaded, split=split, limit=limit, progress=say)
        )
        cost = "unknown (no price for this model in the configuration)"
        if guess.cost_usd is not None:
            cost = f"at most ${guess.cost_usd:.4f}"
        typer.echo(
            f"estimated for {guess.questions} questions on {loaded.llm.model}: "
            f"{guess.input_tokens} input tokens, up to {guess.output_tokens} output tokens, {cost}"
        )
        return
    result = asyncio.run(
        e2e.run_end_to_end(
            adapter,
            loaded,
            split=split,
            config_name=config.stem,
            limit=limit,
            results_dir=results_dir,
            progress=say,
            retry_of=retry_of,
            concurrency=concurrency,
        )
    )
    record = result.record
    typer.echo(f"run: {record.run_id}")
    typer.echo(
        f"{record.benchmark}  split: {record.split}  questions: {record.n_questions}  "
        f"config: {record.config_name} ({record.config_hash[:8]})  commit: {record.git_commit[:12]}"
    )
    for metric, summary in record.metrics.items():
        typer.echo(
            f"{metric:<34} {summary.mean:.4f}  95% CI [{summary.low:.4f}, {summary.high:.4f}]"
            f"  n={summary.n}"
        )
    typer.echo(
        f"tokens: {record.input_tokens} in, {record.output_tokens} out   "
        f"cost: ${record.cost_usd:.4f}"
    )
    if result.errors:
        typer.echo(f"warning: {result.errors} questions failed and are not scored", err=True)
    if result.unpriced:
        typer.echo(
            f"warning: {result.unpriced} answers have no price; cost is a lower bound", err=True
        )
    typer.echo(f"outputs: {result.outputs_path.as_posix()}")


@bench.command("run")
def bench_run(
    name: Annotated[str, typer.Argument(help="Benchmark, for example beir-scifact.")],
    config: Annotated[Path, typer.Option("--config", help="Experiment configuration (YAML).")],
    split: Annotated[
        str | None,
        typer.Option(
            "--split",
            help="dev (default), test, or all (sanity check against published numbers only).",
        ),
    ] = None,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/benchmarks"),
    results_dir: Annotated[Path, typer.Option("--results-dir")] = Path("eval/results"),
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Answer only a stable sample of this many questions."),
    ] = None,
    estimate: Annotated[
        bool,
        typer.Option("--estimate", help="Print the most the run could cost; call no LLM."),
    ] = False,
    retry_failed: Annotated[
        str | None,
        typer.Option(
            "--retry-failed",
            help="Ask only the failed questions of this run ID again and record a whole run.",
        ),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, help="Questions in flight at once (1: time one)."),
    ] = 4,
) -> None:
    """Run a benchmark, write per-question outputs and append a results row."""
    from eval import runner
    from eval.benchmarks import beir, mtrag, multihop_rag

    try:
        loaded = _config(config)
        if name in (multihop_rag.NAME, mtrag.NAME):
            _bench_end_to_end(
                name,
                loaded,
                config,
                split or loaded.eval.split,
                data_dir,
                results_dir,
                limit,
                estimate,
                retry_failed,
                concurrency,
            )
            return
        if limit is not None or estimate or retry_failed:
            raise ValueError(
                f"--limit, --estimate and --retry-failed are for end-to-end benchmarks, not {name}"
            )
        adapter = beir.adapter_for(name, data_dir, Path(loaded.eval.splits_dir))
        result = asyncio.run(
            runner.run_benchmark(
                adapter,
                loaded,
                split=split or loaded.eval.split,
                config_name=config.stem,
                results_dir=results_dir,
                concurrency=concurrency,
                progress=lambda message: typer.echo(message, err=True),
            )
        )
    except (ValueError, LLMError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    record = result.record
    typer.echo(f"run: {record.run_id}")
    typer.echo(
        f"{record.benchmark}  split: {record.split}  questions: {record.n_questions}  "
        f"config: {record.config_name} ({record.config_hash[:8]})  commit: {record.git_commit[:12]}"
    )
    for metric, summary in record.metrics.items():
        typer.echo(
            f"{metric:<11} {summary.mean:.4f}  95% CI [{summary.low:.4f}, {summary.high:.4f}]"
        )
    latency = result.latency_ms
    shown = (
        f"retrieval mean {latency['retrieval_mean']:.0f}  p50 {latency['retrieval_p50']:.0f}  "
        f"p95 {latency['retrieval_p95']:.0f}"
    )
    if "rerank_mean" in latency:
        shown += f"  (rerank mean {latency['rerank_mean']:.0f})"
    typer.echo(f"latency per question (ms): {shown}")
    typer.echo(f"outputs: {result.outputs_path.as_posix()}")


@bench.command("compare")
def bench_compare(
    run_a: Annotated[str, typer.Argument(help="Run ID of the baseline.")],
    run_b: Annotated[str, typer.Argument(help="Run ID to compare with it.")],
    metric: Annotated[str, typer.Option("--metric", help="For example recall@5.")],
    results_dir: Annotated[Path, typer.Option("--results-dir")] = Path("eval/results"),
) -> None:
    """The paired difference of two end-to-end runs (b minus a), overall and per tag."""
    from eval.compare import compare_runs

    try:
        rows = compare_runs(results_dir, run_a, run_b, metric)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{metric}: {run_b} minus {run_a}")
    for row in rows:
        typer.echo(
            f"{row.group:<14} {row.mean_a:.3f} -> {row.mean_b:.3f}   "
            f"{row.diff:+.3f}  95% CI [{row.low:+.3f}, {row.high:+.3f}]  n={row.n}"
        )


evaluate = typer.Typer(no_args_is_help=True, help="Calibration and evaluation helpers.")
app.add_typer(evaluate, name="eval")


@evaluate.command("calibrate-abstention")
def eval_calibrate_abstention(
    benchmark: Annotated[
        str, typer.Option("--benchmark", help="multihop-rag or mtrag (dev split).")
    ] = "multihop-rag",
    config: Annotated[
        Path, typer.Option("--config", help="A configuration with a reranker (configs/gpu.yaml).")
    ] = Path("configs/gpu.yaml"),
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/benchmarks"),
    max_false_abstention: Annotated[
        float,
        typer.Option("--max-false-abstention", help="Most answerable questions it may give up."),
    ] = 0.05,
    run: Annotated[
        str | None,
        typer.Option("--run", help="A finished end-to-end run to replay with the gate."),
    ] = None,
    results_dir: Annotated[Path, typer.Option("--results-dir")] = Path("eval/results"),
    plot: Annotated[Path | None, typer.Option("--plot", help="Write the plot (SVG).")] = None,
    threshold: Annotated[
        float | None,
        typer.Option("--threshold", help="Show this threshold instead of choosing one."),
    ] = None,
    scores_file: Annotated[
        Path | None,
        typer.Option(
            "--scores-file", help="Read the scores from it if it exists, else write them."
        ),
    ] = None,
) -> None:
    """Sweep the abstention threshold on the dev split: no LLM is called, nothing is recorded."""
    from eval import calibrate
    from eval.benchmarks import mtrag, multihop_rag

    say = lambda message: typer.echo(message, err=True)  # noqa: E731
    try:
        loaded = load_runtime_config(config)
        module = mtrag if benchmark == mtrag.NAME else multihop_rag
        adapter = module.adapter_for(data_dir, Path(loaded.eval.splits_dir))
        if scores_file is not None and scores_file.is_file():
            scored = calibrate.load_scores(scores_file)
            typer.echo(f"scores read from {scores_file.as_posix()}", err=True)
        else:
            scored = asyncio.run(
                calibrate.score_questions(adapter, loaded, split="dev", progress=say)
            )
            if scores_file is not None:
                calibrate.save_scores(scores_file, scored)
        lines = [] if run is None else calibrate.read_outputs(results_dir, run)
        points = calibrate.sweep(scored)
        chosen = (
            calibrate.choose(points, max_false_abstention=max_false_abstention)
            if threshold is None
            else calibrate.at_threshold(scored, threshold)
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    unanswerable = sum(x.unanswerable for x in scored)
    typer.echo(
        f"{benchmark} dev: {len(scored)} questions, {unanswerable} unanswerable, "
        f"reranker {loaded.reranker.model}"
    )
    typer.echo(
        calibrate.format_table(
            points,
            chosen,
            accuracy=None
            if run is None
            else (lambda t: calibrate.gated_accuracy(scored, lines, t)),
        )
    )
    kind = "chosen" if threshold is None else "given"
    typer.echo(
        f"{kind} threshold {chosen.threshold:.4f}: abstains on {chosen.abstain_recall:.1%} of "
        f"the unanswerable questions, gives up on {chosen.false_abstention:.1%} of the "
        "answerable ones"
    )
    if run is not None:
        typer.echo(
            f"accuracy of run {run}: {calibrate.gated_accuracy(scored, lines, -math.inf):.3f} "
            f"as run, {calibrate.gated_accuracy(scored, lines, chosen.threshold):.3f} "
            "with the chosen threshold in front of it"
        )
    if plot is not None:
        plot.parent.mkdir(parents=True, exist_ok=True)
        title = f"{benchmark} dev: abstention threshold (n = {len(scored)})"
        plot.write_text(calibrate.render_svg(points, chosen, title=title), encoding="utf-8")
        typer.echo(f"plot: {plot.as_posix()}")


JudgeConfigOption = Annotated[
    Path, typer.Option("--config", help="Configuration with the judge model (eval.judge).")
]
ResultsDirOption = Annotated[Path, typer.Option("--results-dir")]
EstimateOption = Annotated[
    bool, typer.Option("--estimate", help="Price the judge's calls without making any.")
]


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"error: {exc}", err=True)
    return typer.Exit(code=1)


def _show_estimate(model: str, estimate: Any) -> None:
    cost = "unknown (no price)" if estimate.cost_usd is None else f"${estimate.cost_usd:.4f}"
    typer.echo(
        f"estimated for {model}: {estimate.calls} calls, {estimate.input_tokens} input tokens, "
        f"up to {estimate.output_tokens} output tokens, at most {cost}"
    )


@evaluate.command("label-sample")
def eval_label_sample(
    short_run: Annotated[str, typer.Option("--short-run", help="Run labelled for correctness.")],
    long_run: Annotated[
        str, typer.Option("--long-run", help="Full-sentence run, also labelled for support.")
    ],
    form: Annotated[Path, typer.Option("--form")] = Path("data/labels/multihop-dev-v1.md"),
    config: JudgeConfigOption = Path("configs/bench/mh-verify-none.yaml"),
    n_short: Annotated[int, typer.Option("--n-short")] = 25,
    n_long: Annotated[int, typer.Option("--n-long")] = 25,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/benchmarks"),
    results_dir: ResultsDirOption = Path("eval/results"),
) -> None:
    """Sample answers of two MultiHop-RAG runs into a form to fill in (calls no LLM)."""
    from eval import judging
    from eval.benchmarks import multihop_rag

    try:
        loaded = load_runtime_config(config)
        adapter = multihop_rag.adapter_for(data_dir, Path(loaded.eval.splits_dir))
        count = asyncio.run(
            judging.make_form(
                adapter,
                loaded,
                short_run,
                long_run,
                form,
                results_dir=results_dir,
                n_short=n_short,
                n_long=n_long,
                progress=lambda message: typer.echo(message, err=True),
            )
        )
    except ValueError as exc:
        raise _fail(exc) from exc
    typer.echo(f"{count} answers to label: {form.resolve()}")


@evaluate.command("label")
def eval_label(
    form: Annotated[Path, typer.Argument()] = Path("data/labels/multihop-dev-v1.md"),
) -> None:
    """Fill in a labelling form at the terminal, one empty field at a time (q stops)."""
    from eval import labelling

    try:
        items = labelling.read_items(form.with_suffix(".items.jsonl"))
        text = form.read_text(encoding="utf-8")
        labels = labelling.parse_form(text, items)
        typer.echo(labelling.INSTRUCTIONS)
        for item in items:
            label = labels[item.key]
            fields = [("correctness", label.correctness)]
            fields += [(f"s{i}", value) for i, value in enumerate(label.sentences, start=1)]
            empty = [name for name, value in fields if value is None]
            if not empty:
                continue
            block = labelling.render_form([item]).split("\n---\n\n", 1)[1]
            typer.echo(block)
            for name in empty:
                allowed = ("0", "1", "2") if name == "correctness" else ("y", "n")
                while True:
                    value = (
                        typer.prompt(
                            f"{item.key} {name} ({'/'.join(allowed)}, Enter skips, q stops)",
                            default="",
                            show_default=False,
                        )
                        .strip()
                        .lower()
                    )
                    if value in (*allowed, "", "q"):
                        break
                if value == "q":
                    return
                if value:
                    text = labelling.set_label(text, item.key, name, value)
                    form.write_text(text, encoding="utf-8", newline="\n")
    except ValueError as exc:
        raise _fail(exc) from exc


@evaluate.command("judge-agreement")
def eval_judge_agreement(
    form: Annotated[Path, typer.Argument()] = Path("data/labels/multihop-dev-v1.md"),
    config: JudgeConfigOption = Path("configs/judge-ollama.yaml"),
    out: Annotated[
        Path | None, typer.Option("--out", help="Default: eval/labels/<form>-<model>.json")
    ] = None,
    results_dir: ResultsDirOption = Path("eval/results"),
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 1,
    estimate: EstimateOption = False,
) -> None:
    """Cohen's kappa between your labels and the judge."""
    from eval import judging
    from eval.judge import build_judge

    try:
        loaded = load_runtime_config(config)
        model = loaded.eval.judge.llm.model
        if estimate:
            _show_estimate(model, asyncio.run(judging.estimate_agreement(loaded, form)))
            return
        target = out or Path("eval/labels") / f"{form.stem}-{model.replace(':', '-')}.json"
        measured = asyncio.run(
            judging.measure_agreement(
                loaded,
                form,
                build_judge(loaded),
                out=target,
                results_dir=results_dir,
                concurrency=concurrency,
            )
        )
    except (ValueError, LLMError) as exc:
        raise _fail(exc) from exc
    found = measured.agreement
    typer.echo(f"judge: {model}   labelled answers: {measured.labelled}")
    for name, result in (
        ("correctness (0/1/2)", found.correctness),
        ("faithfulness (per sentence)", found.faithfulness),
    ):
        if result is None:
            typer.echo(f"{name}: nothing to compare")
            continue
        kappa = "undefined" if result.kappa is None else f"{result.kappa:.3f}"
        if result.low is not None:
            kappa += f"  95% CI [{result.low:.3f}, {result.high:.3f}]"
        typer.echo(f"{name}: n={result.n}  agreement {result.observed:.3f}  kappa {kappa}")
        for (mine, theirs), count in sorted(result.table.items()):
            typer.echo(f"    you {mine}, judge {theirs}: {count}")
    typer.echo(f"abstentions scored by rule (left out): {found.rule_graded}")
    if found.failed:
        typer.echo(f"warning: the judge gave no grade for {found.failed} answers", err=True)
    typer.echo(f"labels and grades: {measured.path.as_posix()}")


@evaluate.command("judge")
def eval_judge(
    run_id: Annotated[str, typer.Argument(help="A finished MultiHop-RAG end-to-end run.")],
    config: JudgeConfigOption = Path("configs/judge-ollama.yaml"),
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/benchmarks"),
    results_dir: ResultsDirOption = Path("eval/results"),
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 1,
    estimate: EstimateOption = False,
) -> None:
    """Grade a run's answers (correctness and faithfulness) and record the result."""
    from eval import judging
    from eval.benchmarks import multihop_rag
    from eval.judge import build_judge

    say = lambda message: typer.echo(message, err=True)  # noqa: E731
    try:
        loaded = load_runtime_config(config)
        adapter = multihop_rag.adapter_for(data_dir, Path(loaded.eval.splits_dir))
        if estimate:
            priced = asyncio.run(
                judging.estimate_run(adapter, loaded, run_id, results_dir=results_dir, progress=say)
            )
            _show_estimate(loaded.eval.judge.llm.model, priced)
            return
        graded = asyncio.run(
            judging.grade_run(
                adapter,
                loaded,
                run_id,
                build_judge(loaded),
                results_dir=results_dir,
                concurrency=concurrency,
                progress=say,
            )
        )
    except (ValueError, LLMError) as exc:
        raise _fail(exc) from exc
    record = graded.record
    typer.echo(f"run: {record.run_id}")
    for name, summary in record.metrics.items():
        typer.echo(
            f"{name:<36} {summary.mean:.4f}  95% CI [{summary.low:.4f}, {summary.high:.4f}]  "
            f"n={summary.n}"
        )
    typer.echo(
        f"tokens: {record.input_tokens} in, {record.output_tokens} out   "
        f"cost: ${record.cost_usd:.4f}"
    )
    if graded.failed:
        typer.echo(f"warning: the judge gave no grade for {graded.failed} answers", err=True)


@bench.command("context")
def bench_context(
    run_ids: Annotated[list[str], typer.Argument(help="End-to-end run IDs.")],
    name: Annotated[
        str, typer.Option("--benchmark", help="multihop-rag or mtrag.")
    ] = "multihop-rag",
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/benchmarks"),
    results_dir: Annotated[Path, typer.Option("--results-dir")] = Path("eval/results"),
    config: Annotated[
        Path, typer.Option("--config", help="Configuration (for the splits directory).")
    ] = Path("configs/base.yaml"),
) -> None:
    """How many articles each run's prompts held, and how often all the gold ones were there."""
    from eval import context
    from eval.benchmarks import mtrag, multihop_rag

    module = mtrag if name == mtrag.NAME else multihop_rag
    adapter = module.adapter_for(data_dir, Path(load_runtime_config(config).eval.splits_dir))
    gold: dict[str, set[str]] = {}
    for item in adapter.items("all"):
        gold[item.id] = {span.doc_id for span in item.evidence}
    typer.echo(
        f"{'run':<64} {'n':>4} {'articles':>9} {'chunks':>7} {'all gold':>9} {'gold share':>11}"
    )
    for run_id in run_ids:
        try:
            found = context.coverage_of_run(results_dir, run_id, gold)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(
            f"{run_id:<64} {found.questions:>4} {found.mean_distinct_articles:>9.2f} "
            f"{found.mean_chunks:>7.2f} {found.all_gold_present:>9.3f} "
            f"{found.mean_gold_share:>11.3f}"
        )


@bench.command("report")
def bench_report(
    name: Annotated[str, typer.Argument(help="Benchmark, for example beir-scifact.")],
    split: Annotated[str, typer.Option("--split", help="dev (default), test or all.")] = "dev",
    config_name: Annotated[
        list[str] | None,
        typer.Option("--config-name", help="Runs to show, in order (default: the ladder steps)."),
    ] = None,
    baseline: Annotated[
        str | None, typer.Option("--baseline", help="Compare against this one (default: first).")
    ] = None,
    results_dir: Annotated[Path, typer.Option("--results-dir")] = Path("eval/results"),
) -> None:
    """Compare the latest runs of a benchmark, with intervals and paired differences."""
    from eval import report

    try:
        built = report.build_report(
            results_dir, name, split=split, configs=config_name, baseline=baseline
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report.render(built))


@app.command("llm-ping")
def llm_ping(config: ConfigOption = None) -> None:
    """Send one very short request to the configured LLM and show its tokens and cost."""
    messages = [Message("user", "Reply with the single word: pong")]
    max_tokens = 20

    async def ping(client: LLMClient) -> Completion:
        try:
            return await client.complete(messages, max_tokens=max_tokens)
        finally:
            if isinstance(client, OpenAICompatibleClient):
                await client.aclose()

    try:
        settings = _config(config).llm
        client = build_llm(settings)
        typer.echo(f"model: {settings.model} at {settings.base_url}")
        if isinstance(client, BaseLLMClient):
            # generous: a token is rarely shorter than 3 characters, and chat templates add some
            prompt = sum(len(m.content) for m in messages) // 3 + 60
            worst = client.cost(Usage(prompt, max_tokens, cache_write_tokens=prompt))
            price = "unknown (no price configured)" if worst is None else f"at most ${worst:.6f}"
            typer.echo(f"estimated cost: {price} ({prompt} input, {max_tokens} output tokens)")
        started = time.perf_counter()
        done = asyncio.run(ping(client))
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    elapsed = time.perf_counter() - started
    typer.echo(f"reply: {done.text.strip()}")
    typer.echo(f"model reported: {done.model_id}   finish: {done.finish_reason}")
    cached = done.cached_input_tokens if isinstance(done, MeteredCompletion) else 0
    typer.echo(f"tokens: input {done.input_tokens} (cached {cached}), output {done.output_tokens}")
    cost = done.cost_usd if isinstance(done, MeteredCompletion) else None
    typer.echo(f"cost: {'unknown' if cost is None else f'${cost:.6f}'}   time: {elapsed:.1f} s")


if __name__ == "__main__":
    app()
