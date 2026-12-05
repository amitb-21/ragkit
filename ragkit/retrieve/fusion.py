"""Reciprocal rank fusion (design 11.2): rankings are combined by rank alone, so BM25 scores and
cosine similarities never have to be put on one scale."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ragkit.models import Chunk, ScoredChunk


def rrf(rankings: Sequence[Sequence[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """Every chunk of the rankings once, scored ``sum of 1 / (k + rank)`` over the rankings that
    hold it, best first; equal scores keep the order in which the chunks were first seen."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            scores[result.chunk.chunk_id] += 1.0 / (k + rank)
            chunks[result.chunk.chunk_id] = result.chunk
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    return [ScoredChunk(chunks[chunk_id], scores[chunk_id], "rrf") for chunk_id in ordered]
