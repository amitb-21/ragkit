"""Stable identifiers and content hashing.

IDs must be identical across runs, processes and machines, so nothing here uses Python's salted
``hash()``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def _digest(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stable_id(*parts: str | int) -> str:
    """A deterministic 32-hex-character ID from ordered parts.

    Parts are encoded as a JSON list, so ``("ab", "c")`` and ``("a", "bc")`` differ and a string
    ``"1"`` differs from the integer ``1``.
    """
    return _digest(list(parts))[:32]


def content_hash(text: str, metadata: Mapping[str, Any] | None = None) -> str:
    """SHA-256 of a document's text plus the metadata that should trigger re-ingestion.

    Normalise the text (NFC, whitespace) before calling this so cosmetic edits hash the same.
    """
    return _digest({"text": text, "metadata": dict(metadata or {})})
