"""Calibrating the abstention threshold without an LLM (design 6.2, plan step 4.2).

The pipeline abstains when the best reranker score of a question is below a threshold (or nothing
was retrieved). The label here is "unanswerable" (MultiHop-RAG null queries, MTRAG unanswerable
tasks) and the score is the best reranker score, so the whole calibration needs retrieval and the
reranker but never the LLM. For every threshold the sweep gives:

- abstention recall: the share of unanswerable questions that abstain;
- abstention precision: the share of abstentions that are unanswerable questions;
- false abstention: the share of answerable questions that abstain, which is what the threshold
  costs.

``gated_accuracy`` replays a finished end-to-end run with the gate in front of it, to see what a
threshold would do to accuracy without asking the LLM again.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

from eval import e2e
from ragkit.config import AppConfig
from ragkit.models import Query
from ragkit.ports import LLMClient

Progress = e2e.Progress


@dataclass(frozen=True)
class ScoredQuestion:
    id: str
    unanswerable: bool
    score: float | None  # the best reranker score; None if nothing was retrieved (always abstains)
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Point:
    threshold: float  # abstain below it; -inf abstains only where nothing was retrieved
    abstained: int
    abstain_recall: float
    abstain_precision: float | None  # None if nothing abstained
    false_abstention: float


def _abstains(question: ScoredQuestion, threshold: float) -> bool:
    return question.score is None or question.score < threshold


def _point(questions: Sequence[ScoredQuestion], threshold: float) -> Point:
    unanswerable = [x for x in questions if x.unanswerable]
    answerable = [x for x in questions if not x.unanswerable]
    caught = sum(_abstains(x, threshold) for x in unanswerable)
    given_up = sum(_abstains(x, threshold) for x in answerable)
    abstained = caught + given_up
    return Point(
        threshold=threshold,
        abstained=abstained,
        abstain_recall=caught / len(unanswerable),
        abstain_precision=caught / abstained if abstained else None,
        false_abstention=given_up / len(answerable),
    )


def at_threshold(questions: Sequence[ScoredQuestion], threshold: float) -> Point:
    """The point of one given threshold (to see what another benchmark's choice does here)."""
    sweep(questions)  # the same checks: both kinds of question must be there
    return _point(questions, threshold)


def sweep(questions: Sequence[ScoredQuestion]) -> list[Point]:
    """One point at -inf, one between every two neighbouring scores (a threshold in the middle of
    a gap is not at the mercy of one question's score) and one at +inf (everything abstains)."""
    if not any(x.unanswerable for x in questions):
        raise ValueError("no unanswerable question to calibrate against")
    if all(x.unanswerable for x in questions):
        raise ValueError("no answerable question: nothing to say what a threshold costs")
    scores = sorted({x.score for x in questions if x.score is not None})
    middles = [(low + high) / 2 for low, high in itertools.pairwise(scores)]
    thresholds = [-math.inf, *middles, math.inf]
    return [_point(questions, t) for t in thresholds]


def choose(points: Sequence[Point], *, max_false_abstention: float) -> Point:
    """The point that catches the most unanswerable questions while giving up on no more than
    ``max_false_abstention`` of the answerable ones; among equals, the one giving up the fewest."""
    allowed = [p for p in points if p.false_abstention <= max_false_abstention + 1e-12]
    if not allowed:
        floor = min(p.false_abstention for p in points)
        raise ValueError(
            f"no threshold keeps false abstention within {max_false_abstention:.3f}: "
            f"even the loosest gives up {floor:.3f} (questions with nothing retrieved)"
        )
    return max(allowed, key=lambda p: (p.abstain_recall, -p.false_abstention, p.threshold))


def gated_accuracy(
    questions: Sequence[ScoredQuestion],
    run: Iterable[Mapping[str, Any]],
    threshold: float,
    metric: str = "accuracy",
) -> float:
    """Accuracy of a finished run with the gate in front of it: a question the gate sends to
    "not found" is right if it is unanswerable and wrong if not; the others keep the run's own
    score. Only questions the run scored (without error) count."""
    scores = {x.id: x for x in questions}
    total, right = 0, 0.0
    for line in run:
        question = scores.get(line["id"])
        if question is None or metric not in line.get("metrics", {}) or line.get("error"):
            continue
        total += 1
        if _abstains(question, threshold):
            right += 1.0 if question.unanswerable else 0.0
        else:
            right += float(line["metrics"][metric])
    if total == 0:
        raise ValueError(f"no question in the run has the metric {metric!r}")
    return right / total


class _NoLLM:
    """The LLM of a calibration: it is never asked."""

    model_id = "none"

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("calibration must not call the LLM")

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("calibration must not call the LLM")


async def score_questions(
    adapter: e2e.EndToEndAdapter,
    config: AppConfig,
    *,
    split: str,
    limit: int | None = None,
    llm: LLMClient | None = None,
    concurrency: int = 4,
    progress: Progress | None = None,
) -> list[ScoredQuestion]:
    """The best reranker score of every question of ``split`` over the benchmark's own index
    (built if needed), as the pipeline would retrieve and rerank it. A question is searched as it
    is asked: with no LLM there is no rewriting of a follow-up. No LLM is called."""
    if config.reranker.type == "none":
        raise ValueError(
            "calibration needs a reranker (reranker.type is none): the abstention score is the "
            "reranker's; use configs/gpu.yaml or a benchmark config that extends it"
        )
    if split != "dev":
        raise ValueError(
            "calibrate on the dev split only: the test questions must not choose a threshold"
        )
    say = progress or (lambda message: None)
    e2e.check_config(config, split)
    # A client that is never called, so that no key is needed and nothing can be spent.
    setup = await e2e.prepare_run(adapter, config, split, limit, llm or _NoLLM(), say)
    pipeline = setup.pipeline
    reranker = pipeline.reranker
    assert reranker is not None  # the reranker section is not "none"
    gate = asyncio.Semaphore(concurrency)

    async def score(item: Any) -> ScoredQuestion:
        async with gate:
            found = await pipeline.retriever.retrieve(
                Query(item.question, setup.collection_of(item)), config.retrieval.candidates
            )
            top: float | None = None
            if found:
                ranked = await reranker.rerank(item.question, found, len(found))
                top = ranked[0].score
        return ScoredQuestion(item.id, not item.answerable, top, tuple(item.tags))

    try:
        return list(await asyncio.gather(*(score(item) for item in setup.items)))
    finally:
        await pipeline.aclose()


def read_outputs(results_dir: Path, run_id: str) -> list[dict[str, Any]]:
    path = results_dir / run_id / "outputs.jsonl"
    if not path.is_file():
        raise ValueError(f"no run {run_id!r} with outputs in {results_dir.as_posix()}")
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]


def save_scores(path: Path, questions: Sequence[ScoredQuestion]) -> None:
    """Keep the scores (the slow part: retrieval and reranking) so that a sweep can be redone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": x.id, "unanswerable": x.unanswerable, "score": x.score, "tags": list(x.tags)}
        for x in questions
    ]
    path.write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8")


def load_scores(path: Path) -> list[ScoredQuestion]:
    if not path.is_file():
        raise ValueError(f"no scores file {path.as_posix()}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [ScoredQuestion(r["id"], r["unanswerable"], r["score"], tuple(r["tags"])) for r in rows]


def format_table(
    points: Sequence[Point],
    chosen: Point,
    rows: int = 15,
    accuracy: Callable[[float], float] | None = None,
) -> str:
    """About ``rows`` of the points, evenly spaced, with the chosen one always shown and marked;
    ``accuracy`` adds the accuracy of a run replayed with the gate at each threshold."""
    step = max(1, len(points) // rows)
    shown = [p for i, p in enumerate(points) if i % step == 0 or p is chosen]
    head = "  threshold  abstained  recall  precision  false abstention"
    lines = [head + ("  accuracy" if accuracy is not None else "")]
    for p in shown:
        mark = " <- chosen" if p is chosen else ""
        precision = "     n/a" if p.abstain_precision is None else f"{p.abstain_precision:8.3f}"
        replay = "" if accuracy is None else f"  {accuracy(p.threshold):8.3f}"
        lines.append(
            f"  {p.threshold:9.4f}  {p.abstained:9d}  {p.abstain_recall:6.3f}  {precision}"
            f"  {p.false_abstention:16.3f}{replay}{mark}"
        )
    return "\n".join(lines)


# --- the plot ---------------------------------------------------------------------------------


def _scale(value: float, low: float, high: float, start: float, end: float) -> float:
    return start + (value - low) / (high - low) * (end - start) if high > low else start


def render_svg(points: Sequence[Point], chosen: Point, *, title: str) -> str:
    """Two panels in one SVG, with no plotting library: abstention precision against recall on the
    unanswerable questions (left), and recall, precision and false abstention against the threshold
    (right) with the chosen threshold marked."""
    finite = [p.threshold for p in points if math.isfinite(p.threshold)]
    low, high = (min(finite), max(finite)) if finite else (0.0, 1.0)
    pad = (high - low) * 0.05 or 0.5

    def plotted(t: float) -> float:
        return low - pad if t == -math.inf else high + pad if t == math.inf else t

    width, height, top, bottom = 900, 400, 60, 340
    left_box, right_box = (60, 400), (500, 860)  # x ranges of the two panels
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="24" text-anchor="middle" font-size="15">{escape(title)}</text>',
    ]

    def axes(box: tuple[int, int], xlabel: str, ylabel: str, x0: str, x1: str) -> None:
        a, b = box
        out.append(
            f'<rect x="{a}" y="{top}" width="{b - a}" height="{bottom - top}" '
            'fill="none" stroke="#444"/>'
        )
        out.append(
            f'<text x="{(a + b) / 2}" y="{bottom + 36}" text-anchor="middle">{xlabel}</text>'
        )
        out.append(
            f'<text x="{a - 40}" y="{(top + bottom) / 2}" text-anchor="middle" '
            f'transform="rotate(-90 {a - 40} {(top + bottom) / 2})">{ylabel}</text>'
        )
        out.append(f'<text x="{a}" y="{bottom + 16}" text-anchor="middle">{x0}</text>')
        out.append(f'<text x="{b}" y="{bottom + 16}" text-anchor="middle">{x1}</text>')
        for fraction in (0.0, 0.5, 1.0):
            y = _scale(fraction, 0, 1, bottom, top)
            out.append(f'<text x="{a - 6}" y="{y + 4}" text-anchor="end">{fraction:g}</text>')

    # left: precision against recall
    axes(left_box, "abstention recall (unanswerable)", "abstention precision", "0", "1")
    pr = [
        (p.abstain_recall, p.abstain_precision) for p in points if p.abstain_precision is not None
    ]
    path = " ".join(
        f"{_scale(r, 0, 1, *left_box):.1f},{_scale(pr_, 0, 1, bottom, top):.1f}" for r, pr_ in pr
    )
    out.append(f'<polyline points="{path}" fill="none" stroke="#1f77b4" stroke-width="2"/>')
    if chosen.abstain_precision is not None:
        cx = _scale(chosen.abstain_recall, 0, 1, *left_box)
        cy = _scale(chosen.abstain_precision, 0, 1, bottom, top)
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#d62728"/>')

    # right: rates against the threshold
    axes(
        right_box,
        "threshold (best reranker score)",
        "rate",
        f"{low - pad:.3g}",
        f"{high + pad:.3g}",
    )
    xs = [_scale(plotted(p.threshold), low - pad, high + pad, *right_box) for p in points]
    series: tuple[tuple[str, Sequence[float | None], str], ...] = (
        ("abstention recall", [p.abstain_recall for p in points], "#1f77b4"),
        ("abstention precision", [p.abstain_precision for p in points], "#2ca02c"),
        ("false abstention", [p.false_abstention for p in points], "#d62728"),
    )
    for index, (name, values, colour) in enumerate(series):
        drawn = [
            f"{x:.1f},{_scale(v, 0, 1, bottom, top):.1f}"
            for x, v in zip(xs, values, strict=True)
            if v is not None
        ]
        out.append(
            f'<polyline points="{" ".join(drawn)}" fill="none" stroke="{colour}" stroke-width="2"/>'
        )
        out.append(
            f'<text x="{right_box[0] + (0, 125, 270)[index]}" y="{top - 8}" fill="{colour}">'
            f"{name}</text>"
        )
    cx = _scale(plotted(chosen.threshold), low - pad, high + pad, *right_box)
    out.append(
        f'<line x1="{cx:.1f}" y1="{top}" x2="{cx:.1f}" y2="{bottom}" stroke="#444" '
        'stroke-dasharray="5,4"/>'
    )
    label = (
        "all"
        if chosen.threshold == math.inf
        else ("none" if chosen.threshold == -math.inf else f"{chosen.threshold:.3g}")
    )
    out.append(f'<text x="{cx + 4:.1f}" y="{bottom - 6}">chosen {label}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
