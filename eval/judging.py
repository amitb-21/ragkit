"""Running the judge (plan step 4.4): over a finished end-to-end run, and over the labelled answers
to measure how far it agrees with a person. Both write a results row. Either can first be priced
without calling anything."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval import labelling
from eval.benchmarks.base import BenchmarkAdapter
from eval.e2e import TOKEN_MARGIN, summarize_metrics
from eval.judge import JudgeError, LLMJudge, build_judge, judge_llm_settings
from eval.runner import dense_index, git_revision
from eval.schema import MetricSummary, RunRecord
from eval.stats import bootstrap_ci
from ragkit.config import AppConfig
from ragkit.generate.llm.base import BaseLLMClient, LLMError, MeteredCompletion, Usage
from ragkit.generate.llm.factory import build_llm
from ragkit.models import Answer, Chunk, Completion, Grades, Message
from ragkit.tokenize import create_tokenizer

Progress = Callable[[str], None]


@dataclass(frozen=True)
class Graded:
    record: RunRecord
    failed: int  # answers the judge gave no grade for (recorded, not scored)
    path: Path


@dataclass(frozen=True)
class JudgeEstimate:
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None: the judge model has no price in the configuration


@dataclass(frozen=True)
class Measured:
    agreement: labelling.Agreement
    record: RunRecord
    labelled: int
    path: Path


def _records(results_dir: Path) -> list[RunRecord]:
    path = results_dir / "runs.jsonl"
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    return [RunRecord.model_validate_json(line) for line in text.split("\n") if line]


def _run(results_dir: Path, run_id: str) -> tuple[RunRecord, list[dict[str, Any]]]:
    record = next((r for r in _records(results_dir) if r.run_id == run_id), None)
    path = results_dir / run_id / "outputs.jsonl"
    if record is None or not path.is_file():
        raise ValueError(f"no run {run_id!r} with outputs in {results_dir.as_posix()}")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]
    return record, lines


def _append(results_dir: Path, record: RunRecord) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "runs.jsonl", "a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.model_dump_json() + "\n")


async def _chunks(
    adapter: BenchmarkAdapter,
    config: AppConfig,
    lines: Sequence[dict[str, Any]],
    progress: Progress,
) -> dict[str, Chunk]:
    """The chunks the runs' prompts held, by ID, from the benchmark's index."""
    wanted = {c["chunk_id"] for line in lines for c in line.get("context", ())}
    if not wanted:
        return {}
    store, _, index, _ = await dense_index(adapter, config, progress)
    found = {c.chunk_id: c for c in await store.list_chunks(index) if c.chunk_id in wanted}
    if missing := wanted - set(found):
        raise ValueError(
            f"{len(missing)} chunks of the run are not in the index: use a configuration with the "
            "same chunking as the run"
        )
    return found


def _answer(line: dict[str, Any], chunks: dict[str, Chunk]) -> Answer:
    context = tuple(chunks[c["chunk_id"]] for c in line.get("context", ()))
    return Answer(line["status"], line["answer"], context=context)


async def _prepare(
    adapter: BenchmarkAdapter,
    config: AppConfig,
    run_id: str,
    results_dir: Path,
    progress: Progress,
) -> tuple[RunRecord, list[tuple[dict[str, Any], Any, Answer]]]:
    source, lines = _run(results_dir, run_id)
    answered = [line for line in lines if not line["error"]]
    chunks = await _chunks(adapter, config, answered, progress)
    items = {item.id: item for item in adapter.items("all")}
    return source, [(x, items[x["id"]], _answer(x, chunks)) for x in answered]


async def grade_run(
    adapter: BenchmarkAdapter,
    config: AppConfig,
    run_id: str,
    judge: LLMJudge,
    *,
    results_dir: Path = Path("eval/results"),
    git_commit: str | None = None,
    concurrency: int = 4,
    progress: Progress | None = None,
) -> Graded:
    say = progress or (lambda message: None)
    source, work = await _prepare(adapter, config, run_id, results_dir, say)
    gate = asyncio.Semaphore(concurrency)

    async def one(line: dict[str, Any], item: Any, answer: Answer) -> dict[str, Any]:
        out: dict[str, Any] = {"id": line["id"], "tags": line["tags"], "metrics": {}}
        async with gate:
            try:
                grades = await judge.grade(item, answer)
            except JudgeError as error:
                return {**out, "usage": error.usage, "error": str(error)}
            except LLMError as error:
                return {**out, "error": str(error)}
        metrics = {
            "judge_correctness": float(grades.correctness),
            "judge_correct": float(grades.correctness == 2),
        }
        if grades.sentences:
            supported = sum(ok for _, _, ok in grades.sentences)
            metrics["judge_faithfulness"] = supported / len(grades.sentences)
        return {
            **out,
            "correctness": grades.correctness,
            "reason": grades.reason,
            "sentences": [[s, list(n), ok] for s, n, ok in grades.sentences],
            "rule_graded": grades.rule_graded,
            "usage": dict(grades.usage),
            "metrics": metrics,
            "error": None,
        }

    judged = await asyncio.gather(*(one(*entry) for entry in work))
    path = results_dir / run_id / "judgments.jsonl"
    path.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in judged),
        encoding="utf-8",
        newline="\n",
    )
    now = datetime.now(UTC)
    usage = [line.get("usage", {}) for line in judged]
    record = RunRecord(
        run_id=f"{now:%Y%m%dT%H%M%S%f}-judge-{run_id}",
        timestamp=now.isoformat(),
        benchmark=source.benchmark,
        split=source.split,
        config_name=f"judge-{source.config_name}",
        config_hash=config.config_hash(),
        git_commit=git_commit or git_revision(),
        index_version=config.index_version,
        model_ids={"llm": source.model_ids.get("llm", ""), "judge": judge.model_id},
        n_questions=len(judged),
        metrics=summarize_metrics(judged),
        input_tokens=int(sum(u.get("input_tokens", 0) for u in usage)),
        output_tokens=int(sum(u.get("output_tokens", 0) for u in usage)),
        cost_usd=float(sum(u.get("cost_usd", 0.0) for u in usage)),
    )
    _append(results_dir, record)
    return Graded(record, sum(1 for line in judged if line["error"]), path)


# --- pricing without calling ----------------------------------------------------------------------


class _Counter:
    """Stands in for the judge's model: counts what would be sent and replies so that every call
    the judge would make is made."""

    model_id = "counter"

    def __init__(self, tokenizer: str) -> None:
        self._tokenizer = create_tokenizer(tokenizer)
        self.calls = self.input_tokens = self.output_tokens = 0

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion:
        self.calls += 1
        self.input_tokens += sum(self._tokenizer.count(m.content) for m in messages)
        self.output_tokens += max_tokens
        text = messages[-1].content
        if "Give exactly " in text:
            count = int(text.rsplit("Give exactly ", 1)[1].split()[0])
            reply = json.dumps({"verdicts": [True] * count})
        else:
            reply = '{"score": 2}'
        return MeteredCompletion(reply, 0, 0, self.model_id, "stop")

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _estimate(config: AppConfig, counter: _Counter) -> JudgeEstimate:
    input_tokens = math.ceil(counter.input_tokens * TOKEN_MARGIN)
    client = build_llm(judge_llm_settings(config))
    cost = None
    if isinstance(client, BaseLLMClient):
        cost = client.cost(
            Usage(input_tokens, counter.output_tokens, cache_write_tokens=input_tokens)
        )
    return JudgeEstimate(counter.calls, input_tokens, counter.output_tokens, cost)


async def estimate_run(
    adapter: BenchmarkAdapter,
    config: AppConfig,
    run_id: str,
    *,
    results_dir: Path = Path("eval/results"),
    progress: Progress | None = None,
) -> JudgeEstimate:
    _, work = await _prepare(adapter, config, run_id, results_dir, progress or (lambda m: None))
    counter = _Counter(config.chunker.tokenizer)
    judge = build_judge(config, llm=counter)
    for _, item, answer in work:
        await judge.grade(item, answer)
    return _estimate(config, counter)


async def estimate_agreement(config: AppConfig, form: Path) -> JudgeEstimate:
    """For every item of the form, labelled yet or not."""
    items = labelling.read_items(form.with_suffix(".items.jsonl"))
    counter = _Counter(config.chunker.tokenizer)
    judge = build_judge(config, llm=counter)
    everything = {item.key: labelling.Label(0, ()) for item in items}
    await labelling.grade_items(items, everything, judge, concurrency=1)
    return _estimate(config, counter)


# --- the labelling form and the agreement ---------------------------------------------------------


async def make_form(
    adapter: BenchmarkAdapter,
    config: AppConfig,
    short_run: str,
    long_run: str,
    form: Path,
    *,
    results_dir: Path = Path("eval/results"),
    n_short: int = 25,
    n_long: int = 25,
    progress: Progress | None = None,
) -> int:
    """Write the form and the items behind it. Never overwrites: a form may hold labels."""
    items_path = form.with_suffix(".items.jsonl")
    for path in (form, items_path):
        if path.exists():
            raise ValueError(f"{path.as_posix()} already exists; it may hold labels")
    _, short = _run(results_dir, short_run)
    _, long = _run(results_dir, long_run)
    chunks = await _chunks(adapter, config, long, progress or (lambda m: None))
    items = labelling.sample_items(
        (short_run, short), (long_run, long), chunks, n_short=n_short, n_long=n_long
    )
    labelling.write_items(items_path, items)
    form.write_text(labelling.render_form(items), encoding="utf-8", newline="\n")
    return len(items)


async def measure_agreement(
    config: AppConfig,
    form: Path,
    judge: LLMJudge,
    *,
    out: Path,
    results_dir: Path = Path("eval/results"),
    git_commit: str | None = None,
    concurrency: int = 4,
) -> Measured:
    items = labelling.read_items(form.with_suffix(".items.jsonl"))
    labels = labelling.parse_form(form.read_text(encoding="utf-8"), items)
    labelled = [item for item in items if not labels[item.key].empty]
    if not labelled:
        raise ValueError(f"there are no labels in {form.as_posix()} yet")
    grades = await labelling.grade_items(items, labels, judge, concurrency=concurrency)
    found = labelling.agreement(items, labels, grades)
    rows = []
    for item in items:
        label, grade = labels[item.key], grades.get(item.key)
        graded = grade if isinstance(grade, Grades) else None
        rows.append(
            {
                "key": item.key,
                "question_id": item.question_id,
                "run_id": item.run_id,
                "status": item.status,
                "answer": item.answer,
                "label_correctness": label.correctness,
                "label_sentences": list(label.sentences),
                "judge_correctness": None if graded is None else graded.correctness,
                "judge_sentences": None if graded is None else [s[2] for s in graded.sentences],
                "error": grade.message if isinstance(grade, labelling.Failure) else None,
            }
        )
    section = config.eval.judge
    saved = {
        "judge_model": judge.model_id,
        "prompts": [section.correctness_prompt, section.faithfulness_prompt],
        "items": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(saved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    metrics: dict[str, MetricSummary] = {}
    for name, result in (
        ("correctness", found.correctness),
        ("faithfulness", found.faithfulness),
    ):
        if result is None:
            continue
        same = [float(a == b) for (a, b), n in result.table.items() for _ in range(n)]
        metrics[f"agreement_{name}"] = bootstrap_ci(same)
        if result.kappa is not None and result.low is not None and result.high is not None:
            metrics[f"kappa_{name}"] = MetricSummary(
                mean=result.kappa, low=result.low, high=result.high, n=result.n
            )
    usage = [g.usage for g in grades.values()]
    now = datetime.now(UTC)
    record = RunRecord(
        run_id=f"{now:%Y%m%dT%H%M%S%f}-judge-agreement-{form.stem}",
        timestamp=now.isoformat(),
        benchmark="multihop-rag",
        split="dev",
        config_name="judge-agreement",
        config_hash=config.config_hash(),
        git_commit=git_commit or git_revision(),
        index_version=config.index_version,
        model_ids={"judge": judge.model_id},
        n_questions=len(labelled),
        metrics=metrics,
        input_tokens=int(sum(u.get("input_tokens", 0) for u in usage)),
        output_tokens=int(sum(u.get("output_tokens", 0) for u in usage)),
        cost_usd=float(sum(u.get("cost_usd", 0.0) for u in usage)),
    )
    _append(results_dir, record)
    return Measured(found, record, len(labelled), out)
