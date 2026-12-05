"""Compare the latest runs of a benchmark (design 13.5 and 15.2): a table with bootstrap
intervals, paired differences against a baseline, and the questions whose outcome changed.

The table comes from ``runs.jsonl``. Paired differences need the per-question outputs, which stay
on the machine that made the run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.schema import RunRecord
from eval.stats import paired_bootstrap

# A ladder step is a config named like b2-hybrid; variants such as b0-bm25-plain are not steps.
_STEP = re.compile(r"b(\d+)-[^-]+")
_COLUMNS = (
    ("ndcg@10", "nDCG@10", True),
    ("mrr@10", "MRR@10", False),
    ("recall@10", "Recall@10", False),
    ("recall@100", "Recall@100", True),
)
_PAIRED = ("ndcg@10", "recall@100")
_LISTED = 10  # question IDs shown per change

Scores = dict[str, dict[str, float]]  # question ID -> metric -> value


@dataclass(frozen=True)
class Comparison:
    """One run against the baseline, question by question."""

    config_name: str
    differences: dict[str, tuple[float, float, float]]  # metric -> run - baseline, low, high
    better: int  # questions by nDCG@10
    worse: int
    same: int
    gained: list[str]  # no relevant document in the top 10 before, at least one now
    lost: list[str]


@dataclass(frozen=True)
class Report:
    benchmark: str
    split: str
    runs: list[RunRecord]
    baseline: str
    comparisons: list[Comparison]
    skipped: dict[str, str]  # config name -> why it could not be paired
    warnings: list[str]


def _latest_runs(results_dir: Path, benchmark: str, split: str) -> dict[str, RunRecord]:
    path = results_dir / "runs.jsonl"
    latest: dict[str, RunRecord] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = RunRecord.model_validate_json(line)
                if record.benchmark == benchmark and record.split == split:
                    latest[record.config_name] = record  # rows are appended: the last one wins
    if not latest:
        raise ValueError(f"no {split} runs of {benchmark} in {path}; run: ragkit bench run")
    return latest


def _select(latest: dict[str, RunRecord], configs: Sequence[str] | None) -> list[RunRecord]:
    if configs:
        missing = [name for name in configs if name not in latest]
        if missing:
            raise ValueError(
                f"no run of config {missing[0]!r}; there are: {', '.join(sorted(latest))}"
            )
        return [latest[name] for name in configs]
    steps = {name: match for name in latest if (match := _STEP.fullmatch(name))}
    if not steps:
        return [latest[name] for name in sorted(latest)]
    return [latest[name] for name in sorted(steps, key=lambda n: (int(steps[n][1]), n))]


def _scores(results_dir: Path, run: RunRecord) -> Scores | None:
    path = results_dir / run.run_id / "outputs.jsonl"
    if not path.is_file():
        return None
    outputs = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {o["id"]: o["metrics"] for o in outputs if o["metrics"]}


def _compare(name: str, base: Scores, other: Scores) -> Comparison:
    ids = sorted(base)
    differences = {
        metric: paired_bootstrap([base[i][metric] for i in ids], [other[i][metric] for i in ids])
        for metric in _PAIRED
    }
    change = [other[i]["ndcg@10"] - base[i]["ndcg@10"] for i in ids]
    better = sum(c > 1e-12 for c in change)
    worse = sum(c < -1e-12 for c in change)
    return Comparison(
        name,
        differences,
        better,
        worse,
        len(ids) - better - worse,
        gained=[i for i in ids if base[i]["recall@10"] == 0 < other[i]["recall@10"]],
        lost=[i for i in ids if other[i]["recall@10"] == 0 < base[i]["recall@10"]],
    )


def _warnings(runs: list[RunRecord]) -> list[str]:
    found = []
    if len({r.git_commit for r in runs}) > 1:
        found.append("the runs are from different commits")
    if any(r.git_commit.endswith("-dirty") for r in runs):
        found.append("at least one run was made with uncommitted changes")
    if len({r.n_questions for r in runs}) > 1:
        found.append("the runs do not have the same number of questions")
    if len({r.index_version for r in runs}) > 1:
        found.append("the runs use different index versions")
    return found


def build_report(
    results_dir: Path,
    benchmark: str,
    *,
    split: str = "dev",
    configs: Sequence[str] | None = None,
    baseline: str | None = None,
) -> Report:
    """The latest run of each ladder step (or of each of ``configs``, in that order); ``baseline``
    defaults to the first of them."""
    runs = _select(_latest_runs(results_dir, benchmark, split), configs)
    named = {r.config_name: r for r in runs}
    baseline = baseline or runs[0].config_name
    if baseline not in named:
        raise ValueError(f"baseline {baseline!r} is not in the report: {', '.join(named)}")
    base = _scores(results_dir, named[baseline])
    comparisons: list[Comparison] = []
    skipped: dict[str, str] = {}
    for run in runs:
        if run.config_name == baseline:
            continue
        other = _scores(results_dir, run)
        if base is None or other is None:
            skipped[run.config_name] = "per-question outputs are not on this machine"
        elif base.keys() != other.keys():
            skipped[run.config_name] = "it ran different questions than the baseline"
        else:
            comparisons.append(_compare(run.config_name, base, other))
    return Report(benchmark, split, runs, baseline, comparisons, skipped, _warnings(runs))


def _value(run: RunRecord, metric: str, interval: bool) -> str:
    summary = run.metrics.get(metric)
    if summary is None:
        return "-"
    if not interval:
        return f"{summary.mean:.3f}"
    return f"{summary.mean:.3f} [{summary.low:.3f}, {summary.high:.3f}]"


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _questions(ids: list[str]) -> str:
    if not ids:
        return "0"
    more = ", ..." if len(ids) > _LISTED else ""
    return f"{len(ids)} ({', '.join(ids[:_LISTED])}{more})"


def render(report: Report) -> str:
    """The report as Markdown."""
    heads = [f"{label} [95% CI]" if ci else label for _, label, ci in _COLUMNS]
    lines = [
        f"{report.benchmark}  split: {report.split}  {report.runs[0].n_questions} questions",
        "",
        _row(["config", *heads, "config hash", "commit"]),
        _row(["---"] * (len(heads) + 3)),
    ]
    for run in report.runs:
        values = [_value(run, metric, ci) for metric, _, ci in _COLUMNS]
        commit = run.git_commit[:7] + ("-dirty" if run.git_commit.endswith("-dirty") else "")
        lines.append(_row([run.config_name, *values, run.config_hash[:8], commit]))
    lines += [f"warning: {warning}" for warning in report.warnings]
    if report.comparisons:
        lines += [
            "",
            f"Paired differences vs {report.baseline} (run minus baseline, 95% paired bootstrap; "
            "an interval containing 0 is not significant):",
            "",
            _row(["config", "nDCG@10", "Recall@100", "questions better / worse / same (nDCG@10)"]),
            _row(["---"] * 4),
        ]
        for c in report.comparisons:
            cells = [
                f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"
                for mean, low, high in (c.differences[m] for m in _PAIRED)
            ]
            lines.append(_row([c.config_name, *cells, f"{c.better} / {c.worse} / {c.same}"]))
        lines += ["", f"Questions whose top-10 outcome changed vs {report.baseline}:"]
        lines += [
            f"- {c.config_name}: gained a relevant document: {_questions(c.gained)}; "
            f"lost every relevant document: {_questions(c.lost)}"
            for c in report.comparisons
        ]
    lines += [f"not paired: {name}: {why}" for name, why in report.skipped.items()]
    return "\n".join(lines)
