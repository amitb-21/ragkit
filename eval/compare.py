"""Comparing two end-to-end runs question by question (design 13.5): the paired difference of one
metric with a 95% bootstrap interval, overall and for each tag of the questions (first or later
turn, domain, question type). An interval that contains zero is not a significant difference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eval.stats import paired_bootstrap


@dataclass(frozen=True)
class Comparison:
    group: str  # "all" or a tag
    n: int  # questions in both runs that have the metric
    mean_a: float
    mean_b: float
    diff: float  # mean of b - a
    low: float
    high: float


def _read(results_dir: Path, run_id: str) -> dict[str, dict[str, Any]]:
    path = results_dir / run_id / "outputs.jsonl"
    if not path.is_file():
        raise ValueError(f"no run {run_id!r} with outputs in {results_dir.as_posix()}")
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
    return {line["id"]: line for line in lines if not line.get("error")}


def compare_runs(results_dir: Path, run_a: str, run_b: str, metric: str) -> list[Comparison]:
    """``b - a`` of ``metric``, for the questions both runs answered and scored with it."""
    a, b = _read(results_dir, run_a), _read(results_dir, run_b)
    shared = [
        task
        for task in a
        if task in b and metric in a[task]["metrics"] and metric in b[task]["metrics"]
    ]
    if not shared:
        raise ValueError(f"no question has {metric!r} in both runs")
    groups: dict[str, list[str]] = {"all": shared}
    for task in shared:
        for tag in a[task].get("tags", ()):
            groups.setdefault(tag, []).append(task)
    rows = []
    for group, tasks in groups.items():
        first = [a[t]["metrics"][metric] for t in tasks]
        second = [b[t]["metrics"][metric] for t in tasks]
        diff, low, high = paired_bootstrap(first, second)
        rows.append(
            Comparison(
                group, len(tasks), float(np.mean(first)), float(np.mean(second)), diff, low, high
            )
        )
    return rows
