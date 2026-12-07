"""An end-to-end benchmark run (design 13.5): every question goes through the real pipeline
(retrieve, build the prompt, call the LLM, read the citations), is scored by the benchmark's own
scorer, and is recorded with its tokens and cost.

It reuses the retrieval runner's dense index (built once per chunker, embedder and corpus), then
serves the questions through :class:`ragkit.pipeline.RAGPipeline` over that index, so the run
measures the system as it is served. ``outputs.jsonl`` gets a line per question as it finishes, so
paid work is not lost if the run stops; the summary row of ``runs.jsonl`` is written last, so a run
that fails leaves none.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from eval.benchmarks.base import sample_ids
from eval.runner import dense_index, git_revision, new_run
from eval.schema import EvalItem, MetricSummary, RunRecord
from eval.stats import bootstrap_ci
from ragkit.config import AppConfig
from ragkit.generate.llm.base import BaseLLMClient, LLMError, Usage
from ragkit.generate.llm.factory import build_llm
from ragkit.generate.verify import VerificationError
from ragkit.models import Answer, Document, Query, ScoredChunk, Turn
from ragkit.pipeline import RAGPipeline
from ragkit.ports import LLMClient, Retriever
from ragkit.tokenize import create_tokenizer

TOKEN_MARGIN = 1.3  # our tokenizer's count is not the provider's: leave room in an estimate
SHOWN = 10  # retrieved chunks written to the outputs
VERIFY_REPLY_TOKENS = 400  # a verdict per sentence: at most about 30 sentences
CONDENSE_PROMPT_TOKENS = 150  # the condensing prompt's own text, in an estimate
# A refusal that asking again cannot fix: stop the run instead of paying for every question.
FATAL_STATUSES = frozenset({400, 401, 403, 404})

Progress = Callable[[str], None]


class EndToEndAdapter(Protocol):
    """A benchmark that can be answered end to end. One that has several corpora also offers
    ``domains()``, ``documents_of(domain)`` and ``domain_of(item)`` (a collection per domain is
    then indexed), and one with conversations offers ``history(item)``: the earlier turns."""

    name: str

    def documents(self) -> Iterable[Document]: ...

    def items(self, split: str) -> Iterable[EvalItem]: ...

    def score(self, item: EvalItem, answer: Answer) -> dict[str, float]: ...

    def score_retrieval(
        self, item: EvalItem, retrieved: Sequence[ScoredChunk]
    ) -> dict[str, float]: ...


class _DomainView:
    """One corpus of an adapter with several, as an adapter of its own (its name keys the index)."""

    def __init__(self, adapter: Any, domain: str) -> None:
        self._adapter = adapter
        self._domain = domain
        self.name = f"{adapter.name}-{domain}"

    def documents(self) -> Iterable[Document]:
        documents: Iterable[Document] = self._adapter.documents_of(self._domain)
        return documents

    def items(self, split: str) -> Iterable[EvalItem]:
        items: Iterable[EvalItem] = self._adapter.items(split)
        return items

    def score(self, item: EvalItem, answer: Answer) -> dict[str, float]:
        scores: dict[str, float] = self._adapter.score(item, answer)
        return scores


def _history(adapter: EndToEndAdapter, item: EvalItem) -> list[Turn] | None:
    history = getattr(adapter, "history", None)
    return None if history is None else list(history(item))


@dataclass(frozen=True)
class Estimate:
    """What a run may cost at most: every input token priced as a cache write and every answer as
    long as it may be, with a margin on the input for the difference between tokenizers."""

    questions: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None: the model has no price in the configuration


@dataclass(frozen=True)
class E2EResult:
    record: RunRecord
    outputs_path: Path
    errors: int  # questions the LLM failed to answer (recorded, not scored)
    unpriced: int  # answered questions whose cost is unknown
    index_built: bool


class _Recorder:
    """Passes questions to the retriever and remembers, per question, what it returned."""

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner
        self.last: ContextVar[list[ScoredChunk]] = ContextVar("retrieved")

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        found = await self._inner.retrieve(query, k)
        self.last.set(found)  # a question is one task, so its own context
        return found


@dataclass
class _Setup:
    items: list[EvalItem]
    collections: dict[str, str]  # domain ("" if the benchmark has one corpus) to collection
    adapter: EndToEndAdapter
    pipeline: RAGPipeline
    recorder: _Recorder
    index_built: bool
    models: dict[str, str]
    stopped: bool = False

    def collection_of(self, item: EvalItem) -> str:
        domain_of = getattr(self.adapter, "domain_of", None)
        return self.collections["" if domain_of is None else domain_of(item)]


def check_config(config: AppConfig, split: str) -> None:
    if split not in ("dev", "test", "all"):
        raise ValueError(f"unknown split {split!r}; use dev, test or all")
    if config.vector_store.type == "memory":
        raise ValueError(
            "an end-to-end run needs a persistent vector store (faiss), which the pipeline "
            "reads its chunks from"
        )
    if split == "all" and len(config.retrieval.sources) != 1:
        raise ValueError(
            "split 'all' is only a sanity check of a single retriever against its published "
            "number; use dev for comparisons and decisions"
        )


def _selected(adapter: EndToEndAdapter, split: str, limit: int | None) -> list[EvalItem]:
    items = list(adapter.items(split))
    if not items:
        raise ValueError(f"{adapter.name} has no questions in split {split!r}")
    if limit is not None:
        keep = set(sample_ids((item.id for item in items), limit))
        items = [item for item in items if item.id in keep]
    return items


async def prepare_run(
    adapter: EndToEndAdapter,
    config: AppConfig,
    split: str,
    limit: int | None,
    llm: LLMClient | None,
    progress: Progress,
    only: set[str] | None = None,
) -> _Setup:
    items = _selected(adapter, split, limit)
    if only is not None:
        items = [item for item in items if item.id in only]
    collections: dict[str, str] = {}
    built = False
    embedder_id = ""
    domain_of = getattr(adapter, "domain_of", None)
    if domain_of is None:
        _, embedder, index, built = await dense_index(adapter, config, progress)
        collections[""] = index.removesuffix(f"@{config.index_version}")
        embedder_id = embedder.model_id
    else:
        for domain in sorted({domain_of(item) for item in items}):
            progress(f"corpus {domain}")
            view = _DomainView(adapter, domain)
            _, embedder, index, made = await dense_index(view, config, progress)
            collections[domain] = index.removesuffix(f"@{config.index_version}")
            built, embedder_id = built or made, embedder.model_id
    # A benchmark gives each task its history, so no session store is made or written.
    pipeline = RAGPipeline.from_config(config, llm=llm, sessions=False)
    recorder = _Recorder(pipeline.retriever)
    pipeline.retriever = recorder
    models = {"embedder": embedder_id, "llm": pipeline.llm.model_id}
    return _Setup(items, collections, adapter, pipeline, recorder, built, models)


def _price(config: AppConfig, input_tokens: int, output_tokens: int) -> float | None:
    client = build_llm(config.llm)
    if not isinstance(client, BaseLLMClient):
        return None
    return client.cost(Usage(input_tokens, output_tokens, cache_write_tokens=input_tokens))


async def estimate_cost(
    adapter: EndToEndAdapter,
    config: AppConfig,
    *,
    split: str,
    limit: int | None = None,
    concurrency: int = 4,
    progress: Progress | None = None,
) -> Estimate:
    """Retrieve for the questions and build their prompts, without calling the LLM, to bound what
    the run would cost."""
    say = progress or (lambda message: None)
    check_config(config, split)
    setup = await prepare_run(adapter, config, split, limit, None, say)
    tokenizer = create_tokenizer(config.chunker.tokenizer)
    gate = asyncio.Semaphore(concurrency)

    answer_limit = config.generation.max_answer_tokens
    checks = config.verifier.type == "llm-judge"
    again = checks and config.verifier.policy == "regenerate"

    async def prompt_tokens(item: EvalItem) -> tuple[int, bool]:
        history = _history(adapter, item) or []
        async with gate:
            # The question as asked: a rewrite would need the LLM, so the prompt is sized with it.
            found = await setup.pipeline.retriever.retrieve(
                Query(item.question, setup.collection_of(item)), config.retrieval.candidates
            )
        shown = history[-setup.pipeline.answer_turns :] if setup.pipeline.answer_turns else []
        built = setup.pipeline.prompt.build(item.question, found, shown)
        tokens = sum(tokenizer.count(message.content) for message in built.messages)
        condenses = bool(history) and setup.pipeline.condenser is not None
        if condenses:
            earlier = history[-setup.pipeline.history_turns :]
            text = "\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in earlier)
            tokens += CONDENSE_PROMPT_TOKENS + tokenizer.count(f"{text}\n{item.question}")
        # An LLM verifier reads the sources again with the answer; regenerating sends the prompt
        # and the first answer back, and the second answer is checked too.
        if checks:
            check = sum(tokenizer.count(m.content) for m in built.messages) + answer_limit
            tokens += check
            if again:
                tokens += check + 2 * answer_limit + check
        return tokens, condenses

    try:
        counted = await asyncio.gather(*(prompt_tokens(item) for item in setup.items))
    finally:
        await setup.pipeline.aclose()
    input_tokens = math.ceil(sum(tokens for tokens, _ in counted) * TOKEN_MARGIN)
    per_question = answer_limit
    if checks:
        per_question += VERIFY_REPLY_TOKENS
        if again:
            per_question += answer_limit + VERIFY_REPLY_TOKENS
    output_tokens = len(setup.items) * per_question
    output_tokens += sum(c for _, c in counted) * config.conversation.condense_max_tokens
    return Estimate(
        len(setup.items), input_tokens, output_tokens, _price(config, input_tokens, output_tokens)
    )


def _citation(c: Any) -> dict[str, Any]:
    return {"n": c.n, "doc_id": c.doc_id, "chunk_id": c.chunk_id, "start": c.start, "end": c.end}


async def _answer_one(
    item: EvalItem, adapter: EndToEndAdapter, setup: _Setup, gate: asyncio.Semaphore
) -> dict[str, Any]:
    line: dict[str, Any] = {
        "id": item.id,
        "split": item.split,
        "type": item.tags[0] if item.tags else "",
        "tags": list(item.tags),
        "question": item.question,
        "gold": item.answer,
        "standalone": "",
        "answer": None,
        "status": None,
        "citations": [],
        "retrieved": [],
        "context": [],
        "top_score": None,
        "verification": None,
        "metrics": {},
        "timings_ms": {},
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": None,
        "error": None,
    }
    async with gate:
        if setup.stopped:  # another question was refused for good: do not pay for more
            raise asyncio.CancelledError
        setup.recorder.last.set([])
        try:
            answer = await setup.pipeline.answer(
                Query(item.question, setup.collection_of(item)),
                history=_history(setup.adapter, item),
            )
        except LLMError as error:
            if error.status in FATAL_STATUSES:
                setup.stopped = True
                raise
            line["error"] = str(error)
            line["retrieved"] = _retrieved(setup.recorder.last.get())
            return line
        except VerificationError as error:
            line["error"] = f"verification failed: {error}"
            line["retrieved"] = _retrieved(setup.recorder.last.get())
            return line
    retrieved = setup.recorder.last.get()
    line.update(
        answer=answer.text,
        status=answer.status,
        citations=[_citation(c) for c in answer.citations],
        retrieved=_retrieved(retrieved),
        top_score=answer.top_score,
        context=[
            {"n": n, "doc_id": c.doc_id, "chunk_id": c.chunk_id}
            for n, c in enumerate(answer.context, start=1)
        ],
        metrics={
            **adapter.score(item, answer),
            **adapter.score_retrieval(item, retrieved),
            **_faithfulness(answer),
        },
        verification=_verification(answer),
        timings_ms=dict(answer.timings_ms),
        standalone=answer.standalone_question,
        input_tokens=int(_tokens(answer.usage, "input_tokens")),
        output_tokens=int(_tokens(answer.usage, "output_tokens")),
        cost_usd=_cost(answer.usage),
    )
    return line


def _tokens(usage: Mapping[str, float], name: str) -> float:
    """Of the answer, of rewriting the question and of checking the answer."""
    return sum(usage.get(prefix + name, 0) for prefix in ("", "condense_", "verify_"))


def _share(sentences: Sequence[tuple[str, tuple[int, ...], bool]]) -> float:
    return sum(supported for _, _, supported in sentences) / len(sentences)


def _faithfulness(answer: Answer) -> dict[str, float]:
    """The share of sentences the verifier calls supported: of the answer first generated
    (``faithfulness_before``) and of the one returned (``faithfulness``, only when it makes claims).
    The verifier judges itself, so these say what a policy did, not how right the verifier is."""
    verification = answer.verification
    if verification is None:
        return {}
    first = verification.initial if verification.initial is not None else verification.sentences
    metrics = {"faithfulness_before": _share(first)} if first else {}
    if answer.status == "answered" and verification.sentences:
        metrics["faithfulness"] = _share(verification.sentences)
    return metrics


def _verification(answer: Answer) -> dict[str, Any] | None:
    v = answer.verification
    if v is None:
        return None
    return {
        "sentences": [[text, list(numbers), ok] for text, numbers, ok in v.sentences],
        "initial": None
        if v.initial is None
        else [[text, list(numbers), ok] for text, numbers, ok in v.initial],
    }


def _cost(usage: Any) -> float | None:
    """The answer's cost with the cost of rewriting the question; unknown if either part is."""
    parts = [usage.get("cost_usd")]
    if "condense_input_tokens" in usage:
        parts.append(usage.get("condense_cost_usd"))
    if "verify_input_tokens" in usage:
        parts.append(usage.get("verify_cost_usd"))
    return None if any(part is None for part in parts) else float(sum(parts))


def _retrieved(chunks: Sequence[ScoredChunk]) -> list[dict[str, Any]]:
    return [
        {"doc_id": r.chunk.doc_id, "chunk_id": r.chunk.chunk_id, "score": r.score}
        for r in chunks[:SHOWN]
    ]


def summarize_metrics(lines: Sequence[dict[str, Any]]) -> dict[str, MetricSummary]:
    """Each metric over the questions that have it, overall and for each tag of the questions
    (a question type, a domain, first or later turn)."""
    scored = [line for line in lines if line["metrics"]]
    names = list(dict.fromkeys(name for line in scored for name in line["metrics"]))
    kinds = list(dict.fromkeys(tag for line in scored for tag in line.get("tags", ())))
    summaries: dict[str, MetricSummary] = {}
    for name in names:
        values = [line["metrics"][name] for line in scored if name in line["metrics"]]
        summaries[name] = bootstrap_ci(values)
    for name in names:
        for kind in kinds:
            part = [
                line["metrics"][name]
                for line in scored
                if kind in line.get("tags", ()) and name in line["metrics"]
            ]
            if part:
                summaries[f"{name}/{kind}"] = bootstrap_ci(part)
    return summaries


def _previous(
    results_dir: Path, run_id: str, config: AppConfig, benchmark: str, split: str
) -> tuple[RunRecord, list[dict[str, Any]]]:
    """The recorded run to retry and its output lines, if it is a run that this configuration and
    split can continue."""
    rows = results_dir / "runs.jsonl"
    found = None
    if rows.is_file():
        for text in rows.read_text(encoding="utf-8").splitlines():
            record = RunRecord.model_validate_json(text)
            if record.run_id == run_id:
                found = record
    path = results_dir / run_id / "outputs.jsonl"
    if found is None or not path.is_file():
        raise ValueError(f"no run {run_id!r} with outputs in {results_dir.as_posix()}")
    if found.benchmark != benchmark or found.split != split:
        raise ValueError(
            f"run {run_id} is {found.benchmark} on split {found.split}, not {benchmark} on "
            f"split {split}"
        )
    if found.config_hash != config.config_hash():
        raise ValueError(
            f"run {run_id} was made with another configuration (hash {found.config_hash[:8]}, "
            f"this one is {config.config_hash()[:8]}); a retry must use the same one"
        )
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
    if not any(line["error"] for line in lines):
        raise ValueError(f"run {run_id} has no failed questions to retry")
    return found, lines


async def run_end_to_end(
    adapter: EndToEndAdapter,
    config: AppConfig,
    *,
    split: str,
    config_name: str,
    limit: int | None = None,
    results_dir: Path = Path("eval/results"),
    git_commit: str | None = None,
    llm: LLMClient | None = None,
    concurrency: int = 4,
    progress: Progress | None = None,
    retry_of: str | None = None,
) -> E2EResult:
    """Answer the questions of ``split`` (a stable sample of ``limit`` of them, if given) and
    record the results. A partial run says so in its config name.

    With ``retry_of`` (a run ID) only that run's failed questions are asked again, with the same
    configuration, and merged with its answered ones into a new, whole run; the old row stays."""
    say = progress or (lambda message: None)
    check_config(config, split)
    kept: list[dict[str, Any]] = []
    failed: set[str] | None = None
    if retry_of is not None:
        if limit is not None:
            raise ValueError("a retry repeats a run's own questions; give no limit")
        before, old = _previous(results_dir, retry_of, config, adapter.name, split)
        kept = [line for line in old if not line["error"]]
        failed = {line["id"] for line in old if line["error"]}
        config_name = before.config_name
        limit = None
    if split == "all":
        say(
            "warning: split 'all' includes the test questions; use it only as a sanity check "
            "against a published number, never to compare or decide"
        )
    commit = git_commit or git_revision()
    setup = await prepare_run(adapter, config, split, limit, llm, say, failed)
    name = config_name if limit is None or retry_of else f"{config_name}-limit{limit}"
    now = datetime.now(UTC)
    run_id, directory = new_run(results_dir, f"{now:%Y%m%dT%H%M%S%f}-{adapter.name}-{name}-{split}")
    outputs_path = directory / "outputs.jsonl"
    say(f"answering {len(setup.items)} questions" + (f" (retrying {retry_of})" if retry_of else ""))
    gate = asyncio.Semaphore(concurrency)
    lines: list[dict[str, Any]] = list(kept)
    try:
        with open(outputs_path, "w", encoding="utf-8", newline="\n") as handle:

            async def one(item: EvalItem) -> None:
                line = await _answer_one(item, adapter, setup, gate)
                lines.append(line)
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
                handle.flush()
                if len(lines) % 25 == 0:
                    say(f"answered {len(lines)} of {len(setup.items)}")

            try:
                async with asyncio.TaskGroup() as group:
                    for item in setup.items:
                        group.create_task(one(item))
            except ExceptionGroup as failure:
                raise failure.exceptions[0] from None
    finally:
        if llm is None:
            await setup.pipeline.aclose()
    lines.sort(key=lambda line: line["id"])
    outputs_path.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
        encoding="utf-8",
        newline="\n",
    )
    answered = [line for line in lines if not line["error"]]
    record = RunRecord.model_validate(
        {
            "run_id": run_id,
            "timestamp": now.isoformat(),
            "benchmark": adapter.name,
            "split": split,
            "config_name": name,
            "config_hash": config.config_hash(),
            "git_commit": commit,
            "index_version": config.index_version,
            "model_ids": setup.models,
            "n_questions": len(lines),
            "metrics": summarize_metrics(answered),
            "input_tokens": sum(line["input_tokens"] for line in lines),
            "output_tokens": sum(line["output_tokens"] for line in lines),
            "cost_usd": sum(line["cost_usd"] or 0.0 for line in lines),
        }
    )
    with open(results_dir / "runs.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.model_dump_json() + "\n")
    return E2EResult(
        record,
        outputs_path,
        errors=len(lines) - len(answered),
        unpriced=sum(1 for line in answered if line["cost_usd"] is None and line["input_tokens"]),
        index_built=setup.index_built,
    )
