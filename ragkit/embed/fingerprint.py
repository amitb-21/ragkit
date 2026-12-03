"""Embedder fingerprints: storage, comparison and cache keys."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from ragkit.models import EmbedderFingerprint

type Role = Literal["query", "document"]


def to_json(fp: EmbedderFingerprint) -> str:
    return json.dumps(
        {
            "model_id": fp.model_id,
            "dim": fp.dim,
            "query_prefix": fp.query_prefix,
            "document_prefix": fp.document_prefix,
            "normalize": fp.normalize,
        },
        sort_keys=True,
    )


def from_json(text: str) -> EmbedderFingerprint:
    data = json.loads(text)
    return EmbedderFingerprint(
        model_id=data["model_id"],
        dim=data["dim"],
        query_prefix=data["query_prefix"],
        document_prefix=data["document_prefix"],
        normalize=data["normalize"],
    )


def describe(fp: EmbedderFingerprint) -> str:
    return (
        f"{fp.model_id} (dim {fp.dim}, query prefix {fp.query_prefix!r}, "
        f"document prefix {fp.document_prefix!r}, normalize {fp.normalize})"
    )


def differences(a: EmbedderFingerprint, b: EmbedderFingerprint) -> list[str]:
    """What differs between two fingerprints, one short phrase each."""
    found: list[str] = []
    if a.model_id != b.model_id:
        found.append(f"model: {a.model_id!r} vs {b.model_id!r}")
    if a.dim != b.dim:
        found.append(f"dim: {a.dim} vs {b.dim}")
    if a.query_prefix != b.query_prefix:
        found.append(f"query prefix: {a.query_prefix!r} vs {b.query_prefix!r}")
    if a.document_prefix != b.document_prefix:
        found.append(f"document prefix: {a.document_prefix!r} vs {b.document_prefix!r}")
    if a.normalize != b.normalize:
        found.append(f"normalize: {a.normalize} vs {b.normalize}")
    return found


def cache_key(fp: EmbedderFingerprint, role: Role, text: str) -> str:
    """sha256 of model, dimension, role, that role's prefix, normalisation and the text."""
    prefix = fp.query_prefix if role == "query" else fp.document_prefix
    payload = json.dumps([fp.model_id, fp.dim, role, prefix, fp.normalize, text], ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
