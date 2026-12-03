"""Checks shared by the vector stores."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np

from ragkit.models import Chunk, EmbedderFingerprint


def check_upsert(
    chunks: Sequence[Chunk], vectors: np.ndarray, embedder: EmbedderFingerprint
) -> np.ndarray:
    """Validate an upsert and return the vectors as a contiguous float32 matrix."""
    array = np.asarray(vectors)
    if array.ndim != 2:
        raise ValueError(
            f"vectors must be a 2-D array with one row per chunk, got shape {array.shape}"
        )
    if array.shape[0] != len(chunks):
        raise ValueError(f"vectors has {array.shape[0]} rows but {len(chunks)} chunks were given")
    if array.shape[1] != embedder.dim:
        raise ValueError(
            f"vectors have dimension {array.shape[1]} but the embedder produces "
            f"{embedder.dim}-dimensional vectors"
        )
    matrix = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("vectors must be finite (no NaN or infinity)")
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk_id in one upsert: {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)
    return matrix


def check_query(vector: np.ndarray, dim: int, k: int) -> np.ndarray:
    """Validate a search request and return the query as a float32 vector."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    query = np.asarray(vector, dtype=np.float32)
    if query.ndim != 1:
        raise ValueError(f"query must be a 1-D vector of shape (dim,), got shape {query.shape}")
    if query.shape[0] != dim:
        raise ValueError(
            f"query vector has dimension {query.shape[0]} but this index holds "
            f"{dim}-dimensional vectors"
        )
    return query


def file_stem(index: str) -> str:
    """A file-name-safe form of an index name (reversible with :func:`index_from_stem`)."""
    return quote(index, safe="")


def index_from_stem(stem: str) -> str:
    return unquote(stem)


def replace_file(temp: Path, target: Path) -> None:
    """Atomically move a fully written temporary file over ``target``."""
    os.replace(temp, target)
