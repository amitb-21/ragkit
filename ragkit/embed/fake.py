"""A deterministic embedder for tests: hashed word n-grams, no model, no network."""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Sequence

import numpy as np

from ragkit.models import EmbedderFingerprint
from ragkit.registry import register

_WORD = re.compile(r"\w+")


@register("embedder", "fake")
class FakeEmbedder:
    """Texts that share words get similar vectors; identical texts get identical vectors.

    Each lower-cased word and each adjacent word pair is hashed (SHA-256, so stable across
    processes) to a vector index and a sign; the signed counts are L2-normalised.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"fake-hash-ngram-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> EmbedderFingerprint:
        return EmbedderFingerprint(self.model_id, self._dim)

    def _embed(self, text: str) -> np.ndarray:
        words = _WORD.findall(text.lower())
        features = [*words, *(f"{a} {b}" for a, b in itertools.pairwise(words))]
        if not features:
            features = ["<empty>"]
        vector = np.zeros(self._dim, dtype=np.float64)
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self._dim
            vector[index] += 1.0 if digest[8] & 1 else -1.0
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:  # signs cancelled exactly; fall back to a fixed unit vector
            vector[0] = 1.0
            norm = 1.0
        return (vector / norm).astype(np.float32)

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._embed(text) for text in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)
