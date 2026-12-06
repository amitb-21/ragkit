"""Local embedder on sentence-transformers (CPU torch by default).

Per-model settings (prefixes, normalisation, sequence length, dimension) come from the config; the
dimension and maximum sequence length are checked against the loaded model.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ragkit.embed.presets import BGE_QUERY_PREFIX, check_remote_code
from ragkit.models import EmbedderFingerprint
from ragkit.registry import register

logger = logging.getLogger(__name__)


def _cuda_available() -> bool:
    import torch  # slow import: only when the device is "auto"

    return bool(torch.cuda.is_available())


def _resolve_device(device: str) -> str:
    """``auto`` is ``cuda`` where torch can see a GPU, else ``cpu``; anything else is passed on."""
    if device != "auto":
        return device
    chosen = "cuda" if _cuda_available() else "cpu"
    logger.info("embedder.device is auto: using %s", chosen)
    return chosen


def _load_model(*, model: str, device: str, trust_remote_code: bool, revision: str | None) -> Any:
    from sentence_transformers import SentenceTransformer  # slow import: only when needed

    return SentenceTransformer(
        model, device=device, trust_remote_code=trust_remote_code, revision=revision
    )


@register("embedder", "sentence-transformers")
class SentenceTransformerEmbedder:
    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        dim: int = 384,
        max_seq_length: int = 512,
        query_prefix: str = BGE_QUERY_PREFIX,
        document_prefix: str = "",
        normalize: bool = True,
        trust_remote_code: bool = False,
        revision: str | None = None,
        batch_size: int = 64,
        device: str = "auto",
        loader: Callable[..., Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        check_remote_code(model, trust_remote_code, revision)
        if trust_remote_code:
            logger.warning(
                "trust_remote_code is enabled for %s: this runs code from the model repository "
                "(pinned to revision %s); only use models you trust",
                model,
                revision,
            )
        self._model_id = model
        self._dim = dim
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._normalize = normalize
        self._batch_size = batch_size
        self._lock = threading.Lock()
        load = loader if loader is not None else _load_model
        self._model = load(
            model=model,
            device=_resolve_device(device),
            trust_remote_code=trust_remote_code,
            revision=revision,
        )
        # sentence-transformers 6 renamed this method; older versions only have the old name.
        get_dim = getattr(self._model, "get_embedding_dimension", None)
        if get_dim is None:
            get_dim = self._model.get_sentence_embedding_dimension
        actual_dim = int(get_dim())
        if actual_dim != dim:
            raise ValueError(
                f"embedder.dim is {dim} but {model} produces {actual_dim}-dimensional vectors"
            )
        actual_length = int(self._model.max_seq_length)
        if actual_length != max_seq_length:
            raise ValueError(
                f"embedder.max_seq_length is {max_seq_length} but {model} reads at most "
                f"{actual_length} tokens"
            )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> EmbedderFingerprint:
        return EmbedderFingerprint(
            self._model_id, self._dim, self._query_prefix, self._document_prefix, self._normalize
        )

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        """Batch by length (shortest first, to reduce padding); return rows in input order."""
        count = len(texts)
        if count == 0:
            return np.zeros((0, self._dim), dtype=np.float32)
        prefixed = [prefix + text for text in texts]
        order = sorted(range(count), key=lambda i: len(prefixed[i]))
        out = np.empty((count, self._dim), dtype=np.float32)
        with self._lock:
            for start in range(0, count, self._batch_size):
                indexes = order[start : start + self._batch_size]
                batch = [prefixed[i] for i in indexes]
                vectors = np.asarray(
                    self._model.encode(
                        batch,
                        batch_size=len(batch),
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        normalize_embeddings=False,
                    ),
                    dtype=np.float32,
                )
                if vectors.shape != (len(batch), self._dim):
                    raise ValueError(
                        f"{self._model_id} returned vectors of shape {vectors.shape}, "
                        f"expected {(len(batch), self._dim)}"
                    )
                out[indexes] = vectors
        if self._normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out /= np.where(norms == 0.0, 1.0, norms)
        return out

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return await asyncio.to_thread(self._encode, list(texts), self._document_prefix)

    async def embed_query(self, text: str) -> np.ndarray:
        vectors = await asyncio.to_thread(self._encode, [text], self._query_prefix)
        row: np.ndarray = vectors[0]
        return row
