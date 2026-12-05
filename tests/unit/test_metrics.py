"""Retrieval and abstention metrics against hand-computed values and trec_eval (design 13.2)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pytest
import pytrec_eval

from eval.metrics import (
    abstention_metrics,
    document_relevance,
    grade_chunks,
    mean_reciprocal_rank,
    ndcg_at_k,
    ranked_documents,
    recall_at_k,
    reciprocal_rank,
    span_grade,
)
from eval.schema import EvidenceSpan
from ragkit.models import Chunk, ScoredChunk

RANKED = ["a", "b", "c", "d", "e"]
GRADES = {"b": 2, "d": 1, "z": 1}  # z is relevant but never retrieved


# --- recall -----------------------------------------------------------------------------------


def test_recall_at_k_counts_the_relevant_items_found_in_the_top_k() -> None:
    assert recall_at_k(RANKED, GRADES, 1) == 0.0
    assert recall_at_k(RANKED, GRADES, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, GRADES, 4) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, GRADES, 100) == pytest.approx(2 / 3)


def test_grade_zero_is_not_relevant() -> None:
    assert recall_at_k(["a", "b"], {"a": 0, "b": 1}, 1) == 0.0
    assert recall_at_k(["a", "b"], {"a": 0, "b": 1}, 2) == 1.0


# --- reciprocal rank --------------------------------------------------------------------------


def test_reciprocal_rank_is_one_over_the_rank_of_the_first_relevant_item() -> None:
    assert reciprocal_rank(RANKED, GRADES) == 0.5
    assert reciprocal_rank(RANKED, {"a": 1}) == 1.0
    assert reciprocal_rank(RANKED, {"e": 1}) == 0.2
    assert reciprocal_rank(RANKED, {"z": 1}) == 0.0
    assert reciprocal_rank(RANKED, {"e": 1}, k=4) == 0.0


def test_mrr_is_the_mean_over_questions() -> None:
    questions = [(RANKED, {"a": 1}), (RANKED, {"b": 1}), (RANKED, {"z": 1})]
    assert mean_reciprocal_rank(questions) == pytest.approx((1 + 0.5 + 0) / 3)


# --- nDCG -------------------------------------------------------------------------------------


def test_ndcg_with_exponential_gain_follows_the_formula() -> None:
    # grades at ranks 1..5: 0, 2, 0, 1, 0; ideal order: 2, 1, 1
    dcg = (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(5)
    ideal = (2**2 - 1) / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, GRADES, 5, gain="exponential") == pytest.approx(dcg / ideal)
    at_2 = ((2**2 - 1) / math.log2(3)) / ((2**2 - 1) + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, GRADES, 2, gain="exponential") == pytest.approx(at_2)


def test_ndcg_by_default_uses_the_grade_itself_as_trec_eval_does() -> None:
    dcg = 2 / math.log2(3) + 1 / math.log2(5)
    ideal = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, GRADES, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(RANKED, GRADES, 5, gain="linear") == ndcg_at_k(RANKED, GRADES, 5)


def test_ndcg_is_one_for_an_ideal_ranking_and_zero_for_a_useless_one() -> None:
    assert ndcg_at_k(["b", "d", "z"], GRADES, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "c"], GRADES, 3) == 0.0
    assert ndcg_at_k([], GRADES, 3) == 0.0


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k])
def test_a_question_with_nothing_relevant_has_no_score(metric: object) -> None:
    with pytest.raises(ValueError, match="no relevant"):
        metric(RANKED, {"a": 0}, 5)  # type: ignore[operator]
    with pytest.raises(ValueError, match="no relevant"):
        reciprocal_rank(RANKED, {})


def test_invalid_input_is_refused() -> None:
    with pytest.raises(ValueError, match="k"):
        recall_at_k(RANKED, GRADES, 0)
    with pytest.raises(ValueError, match="more than once"):
        ndcg_at_k(["b", "b"], GRADES, 5)
    with pytest.raises(ValueError, match="negative"):
        ndcg_at_k(RANKED, {"a": -1, "b": 1}, 5)
    with pytest.raises(ValueError, match="gain"):
        ndcg_at_k(RANKED, GRADES, 5, gain="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no questions"):
        mean_reciprocal_rank([])


def random_run(seed: int) -> tuple[dict[str, dict[str, int]], dict[str, list[str]]]:
    """200 questions: graded judgments (0-3) and a ranking that includes unjudged documents."""
    rng = np.random.default_rng(seed)
    qrels: dict[str, dict[str, int]] = {}
    rankings: dict[str, list[str]] = {}
    for q in range(200):
        docs = [f"d{i}" for i in range(int(rng.integers(5, 60)))]
        judged = rng.choice(docs, size=int(rng.integers(1, len(docs))), replace=False)
        grades = {str(d): int(rng.integers(0, 4)) for d in judged}
        grades[str(judged[0])] = int(rng.integers(1, 4))  # at least one relevant
        if rng.random() < 0.5:
            grades["never-retrieved"] = 2
        qrels[f"q{q}"] = grades
        rankings[f"q{q}"] = [str(d) for d in rng.permutation(docs)[: int(rng.integers(1, 40))]]
    return qrels, rankings


def trec(
    qrels: Mapping[str, Mapping[str, int]], rankings: Mapping[str, list[str]], measure: str
) -> dict[str, float]:
    """One trec_eval measure per question, e.g. ``ndcg_cut_10``, ``recall_5`` or ``recip_rank``."""
    run = {q: {d: float(len(docs) - i) for i, d in enumerate(docs)} for q, docs in rankings.items()}
    family = measure if measure == "recip_rank" else measure.rsplit("_", 1)[0]
    evaluator = pytrec_eval.RelevanceEvaluator({q: dict(g) for q, g in qrels.items()}, {family})
    return {q: scores[measure] for q, scores in evaluator.evaluate(run).items()}


@pytest.mark.parametrize("k", [5, 10, 20])
@pytest.mark.parametrize("seed", [0, 1])
def test_ndcg_and_recall_agree_with_trec_eval_on_random_runs(k: int, seed: int) -> None:
    qrels, rankings = random_run(seed)
    linear = trec(qrels, rankings, f"ndcg_cut_{k}")
    # trec_eval's gain is the grade, so grades mapped to 2^g - 1 give the exponential form.
    mapped = {q: {d: 2**g - 1 for d, g in grades.items()} for q, grades in qrels.items()}
    exponential = trec(mapped, rankings, f"ndcg_cut_{k}")
    recall = trec(qrels, rankings, f"recall_{k}")
    for q, ranked in rankings.items():
        assert ndcg_at_k(ranked, qrels[q], k) == pytest.approx(linear[q], abs=1e-9)
        got = ndcg_at_k(ranked, qrels[q], k, gain="exponential")
        assert got == pytest.approx(exponential[q], abs=1e-9)
        assert recall_at_k(ranked, qrels[q], k) == pytest.approx(recall[q], abs=1e-9)


def test_reciprocal_rank_agrees_with_trec_eval() -> None:
    qrels, rankings = random_run(7)
    expected = trec(qrels, rankings, "recip_rank")
    for q, ranked in rankings.items():
        assert reciprocal_rank(ranked, qrels[q]) == pytest.approx(expected[q], abs=1e-9)


# --- spans ------------------------------------------------------------------------------------


def chunk(chunk_id: str, start: int, end: int, doc_id: str = "d") -> Chunk:
    return Chunk(chunk_id, doc_id, "", "", start, end)


@pytest.mark.parametrize(
    ("start", "end", "grade"),
    [
        (0, 500, 2),  # contains the span
        (100, 200, 2),  # exactly the span
        (150, 500, 1),  # its second half
        (0, 101, 1),  # one character of it
        (120, 180, 1),  # inside the span: only part of it
        (0, 100, 0),  # ends where the span starts (offsets are half-open)
        (200, 300, 0),  # starts where it ends
        (300, 400, 0),
    ],
)
def test_a_chunk_is_graded_two_for_the_whole_span_and_one_for_part(
    start: int, end: int, grade: int
) -> None:
    assert span_grade(chunk("c", start, end), [EvidenceSpan("d", 100, 200)]) == grade


def test_a_span_in_another_document_does_not_count_and_the_best_span_wins() -> None:
    spans = [EvidenceSpan("other", 0, 10), EvidenceSpan("d", 40, 60), EvidenceSpan("d", 0, 5)]
    assert span_grade(chunk("c", 0, 10, doc_id="x"), spans) == 0
    assert span_grade(chunk("c", 0, 50), spans) == 2  # all of [0,5), part of [40,60)
    assert span_grade(chunk("c", 45, 50), spans) == 1


def test_grading_all_chunks_keeps_only_the_relevant_ones() -> None:
    chunks = [chunk("a", 0, 100), chunk("b", 80, 220), chunk("c", 150, 300), chunk("e", 400, 500)]
    grades = grade_chunks(chunks, [EvidenceSpan("d", 100, 200)])
    assert grades == {"b": 2, "c": 1}
    assert recall_at_k(["c", "a", "b"], grades, 1) == 0.5


def test_document_level_evidence_is_judged_on_documents() -> None:
    evidence = [EvidenceSpan("d1", relevance=2), EvidenceSpan("d2"), EvidenceSpan("d1")]
    assert document_relevance(evidence) == {"d1": 2, "d2": 1}
    results = [
        ScoredChunk(chunk(c, 0, 1, doc_id=d), s, "dense")
        for c, d, s in [("a", "d3", 0.9), ("b", "d1", 0.8), ("c", "d3", 0.7), ("e", "d2", 0.6)]
    ]
    assert ranked_documents(results) == ["d3", "d1", "d2"]  # first appearance of each
    with pytest.raises(ValueError, match="document_relevance"):
        grade_chunks([chunk("a", 0, 5)], evidence)


# --- abstention -------------------------------------------------------------------------------


def test_abstention_precision_recall_and_false_abstention_rate() -> None:
    #             unanswerable: 4 (3 abstained)         answerable: 6 (1 abstained)
    abstained = [True, True, True, False, True, False, False, False, False, False]
    answerable = [False, False, False, False, True, True, True, True, True, True]
    result = abstention_metrics(abstained, answerable)
    assert result.precision == pytest.approx(3 / 4)
    assert result.recall == pytest.approx(3 / 4)
    assert result.false_abstention_rate == pytest.approx(1 / 6)
    assert (result.abstained, result.unanswerable, result.answerable) == (4, 4, 6)


def test_abstention_ratios_with_an_empty_denominator_are_undefined() -> None:
    never = abstention_metrics([False, False], [True, False])
    assert never.precision is None
    assert never.recall == 0.0
    only_answerable = abstention_metrics([True], [True])
    assert only_answerable.recall is None
    assert only_answerable.precision == 0.0
    assert abstention_metrics([True], [False]).false_abstention_rate is None
    with pytest.raises(ValueError, match="same length"):
        abstention_metrics([True], [True, False])
