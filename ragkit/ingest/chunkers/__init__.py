"""Chunkers. Importing this package registers every built-in chunker."""

from __future__ import annotations

from ragkit.ingest.chunkers import fixed, structure_aware

__all__ = ["fixed", "structure_aware"]
