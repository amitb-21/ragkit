"""Comparing two end-to-end runs question by question (design 13.5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval.compare import compare_runs
from ragkit.cli import app


def write_run(
    results: Path, run_id: str, rows: dict[str, tuple[list[str], dict[str, float]]]
) -> None:
    directory = results / run_id
    directory.mkdir(parents=True)
    lines = [
        {"id": task, "tags": tags, "metrics": metrics, "error": None}
        for task, (tags, metrics) in rows.items()
    ]
    (directory / "outputs.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )


def make_runs(results: Path) -> None:
    first, later = ["first_turn", "fiqa"], ["later_turn", "fiqa"]
    a = {f"t{i}": (first, {"recall@5": 0.9}) for i in range(10)}
    a |= {f"u{i}": (later, {"recall@5": 0.4}) for i in range(10)}
    a["null"] = (["later_turn", "fiqa"], {"null_abstained": 1.0})  # has no recall@5
    b = {f"t{i}": (first, {"recall@5": 0.9}) for i in range(10)}
    b |= {f"u{i}": (later, {"recall@5": 0.6}) for i in range(10)}
    b["null"] = (["later_turn", "fiqa"], {"null_abstained": 1.0})
    write_run(results, "a", a)
    write_run(results, "b", b)


def test_the_difference_is_paired_by_question_overall_and_per_tag(tmp_path: Path) -> None:
    make_runs(tmp_path)
    rows = {r.group: r for r in compare_runs(tmp_path, "a", "b", "recall@5")}
    assert rows["all"].n == 20
    assert rows["all"].mean_a == pytest.approx(0.65) and rows["all"].mean_b == pytest.approx(0.75)
    assert rows["all"].diff == pytest.approx(0.10)
    assert rows["first_turn"].diff == 0.0 and rows["first_turn"].n == 10
    assert rows["later_turn"].diff == pytest.approx(0.2)
    # every question differs by 0.2, so the interval is that single point
    assert rows["later_turn"].low == pytest.approx(0.2)
    assert rows["later_turn"].high == pytest.approx(0.2)
    assert rows["later_turn"].n == 10  # the question without this metric is left out
    assert rows["fiqa"].n == 20


def test_only_questions_in_both_runs_with_the_metric_are_compared(tmp_path: Path) -> None:
    make_runs(tmp_path)
    write_run(tmp_path, "c", {"t0": (["first_turn"], {"recall@5": 0.5})})
    rows = {r.group: r for r in compare_runs(tmp_path, "a", "c", "recall@5")}
    assert rows["all"].n == 1 and rows["all"].diff == pytest.approx(-0.4)


def test_a_missing_run_or_a_metric_nobody_has_is_an_error(tmp_path: Path) -> None:
    make_runs(tmp_path)
    with pytest.raises(ValueError, match="no run"):
        compare_runs(tmp_path, "a", "zzz", "recall@5")
    with pytest.raises(ValueError, match="no question"):
        compare_runs(tmp_path, "a", "b", "nonsense")


def test_the_compare_command_prints_a_table(tmp_path: Path) -> None:
    make_runs(tmp_path)
    done = CliRunner().invoke(
        app, ["bench", "compare", "a", "b", "--metric", "recall@5", "--results-dir", str(tmp_path)]
    )
    assert done.exit_code == 0, done.output
    assert "later_turn" in done.output and "+0.200" in done.output and "n=10" in done.output
    bad = CliRunner().invoke(
        app,
        ["bench", "compare", "a", "zzz", "--metric", "recall@5", "--results-dir", str(tmp_path)],
    )
    assert bad.exit_code == 1 and "no run" in bad.output
