"""How many articles the prompt held and whether it held all the gold ones (plan step 4.1b)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.context import ContextCoverage, context_coverage


def line(qid: str, docs: list[str], *, error: str | None = None) -> dict[str, Any]:
    context = [{"n": n, "doc_id": d, "chunk_id": f"{d}-{n}"} for n, d in enumerate(docs, start=1)]
    return {"id": qid, "context": context, "error": error}


GOLD = {"q1": {"a", "b"}, "q2": {"a", "b"}, "q3": {"c"}, "null": set()}


def test_distinct_articles_and_gold_coverage_over_answerable_questions() -> None:
    lines = [
        line("q1", ["a", "a", "a", "x"]),  # one gold article of two; 2 distinct articles
        line("q2", ["a", "b", "x", "y", "z"]),  # both gold; 5 distinct
        line("q3", ["c", "c"]),  # the only gold article; 1 distinct
    ]
    found = context_coverage(lines, GOLD)
    assert found == ContextCoverage(
        questions=3,
        mean_distinct_articles=pytest.approx((2 + 5 + 1) / 3),
        mean_chunks=pytest.approx((4 + 5 + 2) / 3),
        all_gold_present=pytest.approx(2 / 3),
        mean_gold_share=pytest.approx((0.5 + 1.0 + 1.0) / 3),
    )


def test_questions_without_gold_or_without_a_prompt_are_left_out() -> None:
    lines = [
        line("q1", ["a", "b"]),
        line("null", ["a"]),  # unanswerable: nothing to be present
        line("q2", []),  # nothing retrieved: no prompt was built
        line("q3", ["c"], error="the service is down"),
    ]
    found = context_coverage(lines, GOLD)
    assert found.questions == 1 and found.all_gold_present == 1.0


def test_no_scoreable_question_is_an_error() -> None:
    with pytest.raises(ValueError, match="context"):
        context_coverage([line("null", ["a"])], GOLD)


def test_the_command_reads_a_run_and_the_benchmark_gold(tmp_path: Path) -> None:
    from eval.context import coverage_of_run

    run = tmp_path / "r1"
    run.mkdir()
    rows = [line("q1", ["a", "b"]), line("q3", ["x"])]
    run.joinpath("outputs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    found = coverage_of_run(tmp_path, "r1", GOLD)
    assert (found.questions, found.all_gold_present) == (2, 0.5)
    with pytest.raises(ValueError, match="no run"):
        coverage_of_run(tmp_path, "missing", GOLD)
