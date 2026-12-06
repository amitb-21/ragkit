"""Cross-encoder reranker (design 6.2): the question and each candidate passage are read together
by a small model that scores how well the passage answers the question, and the candidates are
reordered by that score. Slower than the bi-encoder search that found them, so it only sees the
few dozen candidates the retriever hands over.

Passages are batched, the batches run on a worker thread (the model call blocks), and the chunks
come back unchanged, with the model's score and ``source == "rerank"``.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from typing import Any

from ragkit import registry
from ragkit.config import RerankerConfig
from ragkit.embed.sentence_transformers import _resolve_device
from ragkit.models import ScoredChunk
from ragkit.ports import Reranker
from ragkit.registry import register
from ragkit.retrieve import fake as _fake  # noqa: F401  (registers "fake")


def _load_model(
    *, model: str, device: str, max_length: int, revision: str | None, dtype: str | None = None
) -> Any:
    from sentence_transformers import CrossEncoder  # slow import: only when needed

    kwargs: dict[str, Any] = {}
    if dtype is not None:
        kwargs["model_kwargs"] = {"torch_dtype": dtype}
    return CrossEncoder(model, device=device, max_length=max_length, revision=revision, **kwargs)


@register("reranker", "cross-encoder")
class CrossEncoderReranker:
    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        max_length: int = 512,
        device: str = "auto",
        revision: str | None = None,
        dtype: str | None = None,
        loader: Callable[..., Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if dtype not in (None, "float16"):
            raise ValueError(f"dtype must be float16 or unset, got {dtype!r}")
        resolved = _resolve_device(device)
        if dtype == "float16" and not resolved.startswith("cuda"):
            raise ValueError(f"dtype float16 needs a GPU; the device here is {resolved!r}")
        self._model_id = model
        self._batch_size = batch_size
        self._lock = threading.Lock()
        load = loader if loader is not None else _load_model
        options = {} if dtype is None else {"dtype": dtype}
        self._model = load(
            model=model, device=resolved, max_length=max_length, revision=revision, **options
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    def _score(self, question: str, passages: Sequence[str]) -> list[float]:
        scores: list[float] = []
        with self._lock:
            for start in range(0, len(passages), self._batch_size):
                pairs = [(question, text) for text in passages[start : start + self._batch_size]]
                batch = self._model.predict(pairs, batch_size=len(pairs), show_progress_bar=False)
                scores.extend(float(score) for score in batch)
        if len(scores) != len(passages):
            raise ValueError(f"{self._model_id} scored {len(scores)} of {len(passages)} passages")
        return scores

    async def rerank(
        self, question: str, candidates: Sequence[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]:
        if top_n <= 0:
            raise ValueError(f"top_n must be positive, got {top_n}")
        if not candidates:
            return []
        # The text the embedder read (title, heading path and passage), as it was indexed.
        passages = [c.chunk.embed_text or c.chunk.text for c in candidates]
        scores = await asyncio.to_thread(self._score, question, passages)
        # sorted() is stable: candidates with equal scores keep the order they came in.
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        return [ScoredChunk(candidates[i].chunk, scores[i], "rerank") for i in order[:top_n]]


def build_reranker(section: RerankerConfig) -> Reranker | None:
    """The reranker a configuration section describes, or ``None`` for type ``none``. Settings the
    chosen adapter does not take (the model name for ``fake``) are left out."""
    if section.type == "none":
        return None
    spec = section.model_dump()
    accepted = registry.accepted_params("reranker", section.type)
    params = {
        key: value
        for key, value in spec.items()
        if key == "type" or accepted is None or key in accepted
    }
    reranker: Reranker = registry.create("reranker", params)
    return reranker
