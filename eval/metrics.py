"""Retrieval and abstention metrics (design 13.2).

Retrieval metrics work on a ranked list of IDs and a mapping from ID to relevance grade; anything
missing from the mapping, or graded 0, is not relevant. The IDs are chunk IDs when the benchmark
gives evidence spans (:func:`grade_chunks`), document IDs when it judges whole documents
(:func:`document_relevance` and :func:`ranked_documents`).

A question with nothing relevant has no retrieval score: these functions raise, and the caller
leaves such questions (the unanswerable ones) out of retrieval averages.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from eval.schema import EvidenceSpan
from ragkit.models import Chunk, ScoredChunk

Gain = Literal["exponential", "linear"]


def _relevant(ranked: Sequence[str], relevance: Mapping[str, int], k: int | None) -> set[str]:
    """Validate the input and return the relevant IDs."""
    if k is not None and k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(set(ranked)) != len(ranked):
        raise ValueError("the ranking lists an ID more than once")
    if any(grade < 0 for grade in relevance.values()):
        raise ValueError("relevance grades must not be negative")
    relevant = {key for key, grade in relevance.items() if grade > 0}
    if not relevant:
        raise ValueError("no relevant item for this question, so it has no retrieval score")
    return relevant


def recall_at_k(ranked: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """``|relevant in the top k| / |relevant|``."""
    relevant = _relevant(ranked, relevance, k)
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank(
    ranked: Sequence[str], relevance: Mapping[str, int], k: int | None = None
) -> float:
    """``1 / rank`` of the first relevant item (within the top ``k`` if given), else 0."""
    relevant = _relevant(ranked, relevance, k)
    for rank, key in enumerate(ranked[:k], start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    questions: Iterable[tuple[Sequence[str], Mapping[str, int]]], k: int | None = None
) -> float:
    """MRR: the mean reciprocal rank over ``(ranking, relevance)`` pairs."""
    scores = [reciprocal_rank(ranked, relevance, k) for ranked, relevance in questions]
    if not scores:
        raise ValueError("no questions to average over")
    return sum(scores) / len(scores)


def _dcg(grades: Sequence[int], gain: Gain) -> float:
    return sum(
        (2**grade - 1 if gain == "exponential" else grade) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def ndcg_at_k(
    ranked: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
    gain: Gain = "linear",
) -> float:
    """DCG of the top ``k`` divided by the DCG of an ideal ranking.

    ``gain="linear"``, the default, sums ``rel / log2(rank + 1)`` as trec_eval does, so results
    compare with published BEIR numbers. ``"exponential"`` sums ``(2^rel - 1) / log2(rank + 1)``,
    which rewards highly relevant items more. The two are equal when all grades are 0 or 1.
    """
    if gain not in ("exponential", "linear"):
        raise ValueError(f"gain must be 'exponential' or 'linear', got {gain!r}")
    _relevant(ranked, relevance, k)
    found = [relevance.get(key, 0) for key in ranked[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    return _dcg(found, gain) / _dcg(ideal, gain)


# --- evidence ---------------------------------------------------------------------------------


def span_grade(chunk: Chunk, evidence: Sequence[EvidenceSpan]) -> int:
    """2 if the chunk contains a whole gold span, 1 if it contains part of one, else 0."""
    best = 0
    for span in evidence:
        if span.start is None or span.end is None:
            raise ValueError(
                f"evidence for {span.doc_id!r} has no span; use document_relevance for "
                "document-level judgments"
            )
        if span.doc_id != chunk.doc_id or max(chunk.start, span.start) >= min(chunk.end, span.end):
            continue
        if chunk.start <= span.start and span.end <= chunk.end:
            return 2
        best = 1
    return best


def grade_chunks(chunks: Iterable[Chunk], evidence: Sequence[EvidenceSpan]) -> dict[str, int]:
    """The relevant chunks and their grades. Pass every chunk of the index (or at least of the
    evidence documents): recall and the ideal DCG count the relevant chunks that were missed."""
    grades = {chunk.chunk_id: span_grade(chunk, evidence) for chunk in chunks}
    return {chunk_id: grade for chunk_id, grade in grades.items() if grade > 0}


def document_relevance(evidence: Sequence[EvidenceSpan]) -> dict[str, int]:
    """Document ID to grade, from document-level judgments (or the documents of any spans)."""
    grades: dict[str, int] = {}
    for span in evidence:
        grades[span.doc_id] = max(grades.get(span.doc_id, 0), span.relevance)
    return grades


def ranked_documents(results: Sequence[ScoredChunk]) -> list[str]:
    """The documents of a chunk ranking, each at the position of its best chunk."""
    return list(dict.fromkeys(result.chunk.doc_id for result in results))


# --- abstention -------------------------------------------------------------------------------


@dataclass(frozen=True)
class AbstentionMetrics:
    """How well ``NOT_FOUND`` picks out unanswerable questions. A ratio with nothing in its
    denominator is ``None``, not 0."""

    precision: float | None  # of the abstentions, how many were on unanswerable questions
    recall: float | None  # of the unanswerable questions, how many were abstained on
    false_abstention_rate: float | None  # of the answerable questions, how many were abstained on
    abstained: int
    unanswerable: int
    answerable: int


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def abstention_metrics(abstained: Sequence[bool], answerable: Sequence[bool]) -> AbstentionMetrics:
    """``abstained[i]`` and ``answerable[i]`` describe question ``i``."""
    if len(abstained) != len(answerable):
        raise ValueError("abstained and answerable must have the same length")
    pairs = list(zip(abstained, answerable, strict=True))
    correct = sum(a and not ok for a, ok in pairs)
    false = sum(a and ok for a, ok in pairs)
    n_abstained = sum(abstained)
    n_answerable = sum(answerable)
    n_unanswerable = len(pairs) - n_answerable
    return AbstentionMetrics(
        precision=_ratio(correct, n_abstained),
        recall=_ratio(correct, n_unanswerable),
        false_abstention_rate=_ratio(false, n_answerable),
        abstained=n_abstained,
        unanswerable=n_unanswerable,
        answerable=n_answerable,
    )
