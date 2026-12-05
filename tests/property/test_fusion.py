"""Fusion neither loses nor repeats a chunk (design 11.2)."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from ragkit.models import Chunk, ScoredChunk
from ragkit.retrieve.fusion import rrf

chunk_ids = st.integers(0, 30).map(str)
rankings = st.lists(st.lists(chunk_ids, unique=True, max_size=20), max_size=5)


@given(rankings, st.integers(1, 100))
def test_every_input_chunk_comes_out_exactly_once(lists: list[list[str]], k: int) -> None:
    scored = [
        [ScoredChunk(Chunk(i, i, i, i, 0, 1), 1.0, "dense") for i in ranking] for ranking in lists
    ]
    fused = rrf(scored, k=k)
    out = [r.chunk.chunk_id for r in fused]
    assert len(out) == len(set(out))
    assert set(out) == {i for ranking in lists for i in ranking}
    assert [r.score for r in fused] == sorted((r.score for r in fused), reverse=True)
