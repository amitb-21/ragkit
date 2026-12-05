"""The comparison report: latest runs side by side, with paired differences (design 13.5, 15.2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval.report import build_report, render
from eval.schema import RunRecord
from eval.stats import bootstrap_ci, paired_bootstrap
from ragkit.cli import app

# per question: (ndcg@10, recall@10, recall@100)
B0 = {"q1": (0.0, 0.0, 0.5), "q2": (1.0, 1.0, 1.0), "q3": (0.5, 1.0, 1.0), "q4": (0.5, 1.0, 1.0)}
B1 = {"q1": (0.6, 1.0, 1.0), "q2": (0.0, 0.0, 1.0), "q3": (0.9, 1.0, 1.0), "q4": (0.5, 1.0, 1.0)}


def add_run(
    results: Path,
    name: str,
    scores: dict[str, tuple[float, float, float]],
    *,
    stamp: str = "01",
    split: str = "dev",
    benchmark: str = "beir-tiny",
    commit: str = "abc",
    outputs: bool = True,
) -> str:
    run_id = f"{stamp}-{benchmark}-{name}-{split}"
    columns = dict(
        zip(("ndcg@10", "recall@10", "recall@100"), zip(*scores.values(), strict=True), strict=True)
    )
    record = RunRecord(
        run_id=run_id,
        timestamp=f"2026-12-05T10:00:{stamp}+00:00",
        benchmark=benchmark,
        split=split,
        config_name=name,
        config_hash=f"hash-{name}",
        git_commit=commit,
        index_version="v1",
        model_ids={},
        n_questions=len(scores),
        metrics={metric: bootstrap_ci(list(values)) for metric, values in columns.items()},
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
    )
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "runs.jsonl", "a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
    if outputs:
        (results / run_id).mkdir()
        lines = [
            json.dumps({"id": q, "metrics": dict(zip(columns, values, strict=True))})
            for q, values in scores.items()
        ]
        (results / run_id / "outputs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_id


def test_the_latest_run_of_each_ladder_step_in_order(tmp_path: Path) -> None:
    add_run(tmp_path, "b1-dense", B1, stamp="01")
    add_run(tmp_path, "b0-bm25", B1, stamp="02")
    latest = add_run(tmp_path, "b0-bm25", B0, stamp="03")
    add_run(tmp_path, "b0-bm25-plain", B0, stamp="04")
    add_run(tmp_path, "b0-bm25", B1, stamp="05", split="all")
    add_run(tmp_path, "b0-bm25", B1, stamp="06", benchmark="beir-other")
    report = build_report(tmp_path, "beir-tiny")
    assert [r.config_name for r in report.runs] == ["b0-bm25", "b1-dense"]
    assert report.runs[0].run_id == latest
    assert report.baseline == "b0-bm25"
    named = build_report(tmp_path, "beir-tiny", configs=["b0-bm25-plain", "b0-bm25"])
    assert [r.config_name for r in named.runs] == ["b0-bm25-plain", "b0-bm25"]
    assert named.baseline == "b0-bm25-plain"


def test_paired_differences_and_the_questions_whose_outcome_changed(tmp_path: Path) -> None:
    add_run(tmp_path, "b0-bm25", B0, stamp="01")
    add_run(tmp_path, "b1-dense", B1, stamp="02")
    (comparison,) = build_report(tmp_path, "beir-tiny").comparisons
    assert comparison.config_name == "b1-dense"
    expected = paired_bootstrap([v[0] for v in B0.values()], [v[0] for v in B1.values()])
    assert comparison.differences["ndcg@10"] == pytest.approx(expected)
    assert sorted(comparison.differences) == ["ndcg@10", "recall@100"]
    assert (comparison.better, comparison.worse, comparison.same) == (2, 1, 1)
    assert comparison.gained == ["q1"]  # nothing relevant in the top 10 before, something now
    assert comparison.lost == ["q2"]


def test_the_table_shows_every_run_with_intervals(tmp_path: Path) -> None:
    add_run(tmp_path, "b0-bm25", B0, stamp="01")
    add_run(tmp_path, "b1-dense", B1, stamp="02")
    text = render(build_report(tmp_path, "beir-tiny"))
    assert "beir-tiny" in text and "split: dev" in text and "4 questions" in text
    row = next(line for line in text.splitlines() if line.startswith("| b0-bm25 "))
    assert "0.500 [" in row and "abc" in row and "hash-b0-" in row
    assert "nDCG@10" in text and "Recall@100" in text
    assert "vs b0-bm25" in text and "q1" in text and "q2" in text


def test_runs_that_cannot_be_paired_say_why(tmp_path: Path) -> None:
    add_run(tmp_path, "b0-bm25", B0, stamp="01")
    add_run(tmp_path, "b1-dense", B1, stamp="02", outputs=False)
    add_run(tmp_path, "b2-hybrid", {"q1": B1["q1"], "other": B1["q2"]}, stamp="03")
    report = build_report(tmp_path, "beir-tiny")
    assert report.comparisons == []
    text = render(report)
    assert "b1-dense" in text and "outputs" in text
    assert "b2-hybrid" in text and "different questions" in text


def test_runs_from_different_commits_or_a_changed_tree_are_flagged(tmp_path: Path) -> None:
    add_run(tmp_path, "b0-bm25", B0, stamp="01", commit="aaa")
    add_run(tmp_path, "b1-dense", B1, stamp="02", commit="bbb-dirty")
    text = render(build_report(tmp_path, "beir-tiny"))
    assert "warning" in text and "different commits" in text and "uncommitted" in text


def test_another_baseline_can_be_chosen(tmp_path: Path) -> None:
    add_run(tmp_path, "b0-bm25", B0, stamp="01")
    add_run(tmp_path, "b1-dense", B1, stamp="02")
    report = build_report(tmp_path, "beir-tiny", baseline="b1-dense")
    assert [c.config_name for c in report.comparisons] == ["b0-bm25"]
    with pytest.raises(ValueError, match=r"baseline 'b9'"):
        build_report(tmp_path, "beir-tiny", baseline="b9")


def test_nothing_to_report_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bench run"):
        build_report(tmp_path, "beir-tiny")
    add_run(tmp_path, "b0-bm25", B0)
    with pytest.raises(ValueError, match=r"no dev|bench run"):
        build_report(tmp_path, "beir-missing")
    with pytest.raises(ValueError, match="b7"):
        build_report(tmp_path, "beir-tiny", configs=["b7"])


def test_cli_bench_report(tmp_path: Path) -> None:
    add_run(tmp_path, "b0-bm25", B0, stamp="01")
    add_run(tmp_path, "b1-dense", B1, stamp="02")
    result = CliRunner().invoke(
        app, ["bench", "report", "beir-tiny", "--results-dir", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "| b1-dense " in result.output
    failed = CliRunner().invoke(app, ["bench", "report", "nope", "--results-dir", str(tmp_path)])
    assert failed.exit_code == 1 and "error:" in failed.output
