"""The shared evaluation formats: items, evidence and results rows (design 13.1, 13.5)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from eval.schema import EvalItem, EvidenceSpan, MetricSummary, RunRecord

DESIGN_EXAMPLE = {
    "id": "multihop-0042",
    "benchmark": "multihop-rag",
    "question": "Which company reported higher revenue growth in Q3, ...?",
    "answer": "...",
    "evidence": [{"doc_id": "news-0313", "start": 1180, "end": 1420}],
    "answerable": True,
    "tags": ["comparison"],
    "split": "dev",
}


def test_the_example_item_from_the_design_loads_and_round_trips() -> None:
    item = EvalItem.model_validate(DESIGN_EXAMPLE)
    assert item.evidence == (EvidenceSpan("news-0313", 1180, 1420),)
    assert item.tags == ("comparison",)
    assert EvalItem.model_validate_json(item.model_dump_json()) == item


@pytest.mark.parametrize(
    "evidence",
    [
        {"doc_id": "d", "start": 5},  # half a span
        {"doc_id": "d", "end": 5},
        {"doc_id": "d", "start": 5, "end": 5},  # empty
        {"doc_id": "d", "start": -1, "end": 5},
        {"doc_id": "", "start": 0, "end": 5},
        {"doc_id": "d", "relevance": 0},
    ],
)
def test_broken_evidence_is_refused(evidence: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvalItem.model_validate({**DESIGN_EXAMPLE, "evidence": [evidence]})


@pytest.mark.parametrize("change", [{"split": "train"}, {"id": ""}, {"extra": 1}])
def test_broken_items_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvalItem.model_validate({**DESIGN_EXAMPLE, **change})


def record() -> dict[str, Any]:
    return {
        "run_id": "r1",
        "timestamp": "2026-12-05T10:00:00+00:00",
        "benchmark": "beir-scifact",
        "split": "dev",
        "config_name": "b0-bm25",
        "config_hash": "abc",
        "git_commit": "def",
        "index_version": "v1",
        "model_ids": {"embedder": "BAAI/bge-small-en-v1.5"},
        "n_questions": 90,
        "metrics": {"ndcg@10": {"mean": 0.6, "low": 0.55, "high": 0.65, "n": 90}},
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }


def test_a_results_row_round_trips() -> None:
    row = RunRecord.model_validate(record())
    assert row.metrics["ndcg@10"] == MetricSummary(mean=0.6, low=0.55, high=0.65, n=90)
    assert RunRecord.model_validate_json(row.model_dump_json()) == row


@pytest.mark.parametrize("missing", sorted(record()))
def test_a_results_row_cannot_leave_a_required_field_out(missing: str) -> None:
    incomplete = record()
    del incomplete[missing]
    with pytest.raises(ValidationError, match=missing):
        RunRecord.model_validate(incomplete)
