"""Embedding cache: vectors stored in SQLite, keyed by model, role, prefix, normalisation, text."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ragkit.embed.fingerprint import Role, cache_key
from ragkit.models import EmbedderFingerprint
from ragkit.ports import Embedder

_CHUNK = 500  # keys per SELECT (SQLite limits the number of variables)


class EmbeddingCache:
    """A persistent ``key -> float32 vector`` store. ``":memory:"`` keeps it in process."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS embeddings ("
                "key TEXT PRIMARY KEY, dim INTEGER NOT NULL, vec BLOB NOT NULL)"
            )
            self._db.commit()

    def get_many(self, keys: Sequence[str], dim: int) -> dict[str, np.ndarray]:
        """Stored vectors for ``keys``; rows of the wrong size count as missing."""
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for start in range(0, len(keys), _CHUNK):
                part = list(keys[start : start + _CHUNK])
                marks = ",".join("?" * len(part))
                rows = self._db.execute(
                    f"SELECT key, dim, vec FROM embeddings WHERE key IN ({marks})", part
                ).fetchall()
                for key, stored_dim, blob in rows:
                    if stored_dim == dim and len(blob) == dim * 4:
                        found[key] = np.frombuffer(blob, dtype=np.float32).copy()
        return found

    def put_many(self, items: Mapping[str, np.ndarray]) -> None:
        rows = [
            (key, int(vec.shape[0]), np.asarray(vec, dtype=np.float32).tobytes())
            for key, vec in items.items()
        ]
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings (key, dim, vec) VALUES (?, ?, ?)", rows
            )
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(row[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()


class CachedEmbedder:
    """Wraps an embedder: each distinct (model, role, prefix, normalise, text) is embedded once."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self._inner = inner
        self.cache = cache
        self.hits = 0
        self.misses = 0

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def fingerprint(self) -> EmbedderFingerprint:
        return self._inner.fingerprint

    async def _embed(self, texts: Sequence[str], role: Role) -> np.ndarray:
        dim = self._inner.dim
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        fingerprint = self._inner.fingerprint
        keys = [cache_key(fingerprint, role, text) for text in texts]
        first_text: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            first_text.setdefault(key, text)
        found = self.cache.get_many(list(first_text), dim)
        missing = [key for key in first_text if key not in found]
        self.hits += len(found)
        self.misses += len(missing)
        if missing:
            missing_texts = [first_text[key] for key in missing]
            if role == "document":
                fresh = await self._inner.embed_documents(missing_texts)
            else:
                fresh = np.stack([await self._inner.embed_query(t) for t in missing_texts])
            computed = {key: fresh[i] for i, key in enumerate(missing)}
            self.cache.put_many(computed)
            found.update(computed)
        return np.stack([found[key] for key in keys]).astype(np.float32, copy=False)

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return await self._embed(texts, "document")

    async def embed_query(self, text: str) -> np.ndarray:
        vectors = await self._embed([text], "query")
        row: np.ndarray = vectors[0]
        return row
