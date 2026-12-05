"""Reciprocal rank fusion on hand-made rankings (design 11.2)."""

from __future__ import annotations

import pytest

from ragkit.models import Chunk, ScoredChunk
from ragkit.retrieve.fusion import rrf


def ranking(source: str, *ids: str) -> list[ScoredChunk]:
    chunks = [Chunk(i, f"doc-{i}", i, i, 0, 1) for i in ids]
    return [ScoredChunk(c, 100.0 - n, source) for n, c in enumerate(chunks)]


def ids(results: list[ScoredChunk]) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def test_a_chunk_in_both_lists_beats_one_in_a_single_list() -> None:
    fused = rrf([ranking("dense", "a", "both"), ranking("keyword", "b", "both")])
    assert ids(fused)[0] == "both"


def test_scores_are_the_sum_of_reciprocal_ranks_and_ignore_the_input_scores() -> None:
    fused = rrf([ranking("dense", "a", "b", "c"), ranking("keyword", "c", "a")], k=60)
    scores = {r.chunk.chunk_id: r.score for r in fused}
    assert scores == pytest.approx({"a": 1 / 61 + 1 / 62, "b": 1 / 62, "c": 1 / 63 + 1 / 61})
    assert ids(fused) == ["a", "c", "b"]
    assert {r.source for r in fused} == {"rrf"}


def test_k_controls_how_much_the_top_ranks_dominate() -> None:
    lists = [
        ranking("dense", "top", "x", "y", "shared"),
        ranking("keyword", "z", "w", "v", "shared"),
    ]
    assert ids(rrf(lists, k=1))[0] == "top"  # 1/2 beats 1/5 + 1/5
    assert ids(rrf(lists, k=60))[0] == "shared"  # 2/64 beats 1/61


def test_ties_keep_the_order_of_the_first_ranking() -> None:
    assert ids(rrf([ranking("dense", "a"), ranking("keyword", "b")])) == ["a", "b"]


def test_empty_rankings_and_a_bad_k() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []
    with pytest.raises(ValueError, match="k"):
        rrf([], k=0)
