"""A deterministic reranker for tests: no model, no network."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ragkit.models import ScoredChunk
from ragkit.registry import register

_WORD = re.compile(r"\w+")


@register("reranker", "fake")
class FakeReranker:
    """Scores a passage by how many of the question's words it contains; ties keep their order."""

    model_id = "fake"

    async def rerank(
        self, question: str, candidates: Sequence[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]:
        if top_n <= 0:
            raise ValueError(f"top_n must be positive, got {top_n}")
        wanted = set(_WORD.findall(question.lower()))
        scores = [float(len(wanted & set(_WORD.findall(c.chunk.text.lower())))) for c in candidates]
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        return [ScoredChunk(candidates[i].chunk, scores[i], "rerank") for i in order[:top_n]]
