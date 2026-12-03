"""Pieces shared by the chunkers: header text, chunk construction, ids."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ragkit.ids import stable_id
from ragkit.ingest.pages import page_numbers
from ragkit.models import Chunk, Document

DEFAULT_KEEP_TOGETHER_MAX_TOKENS = 512 - 64  # bge-small's max sequence length minus 64


def build_header(title: str, heading_path: tuple[str, ...]) -> str:
    """``title > heading > subheading`` (parts that are empty are left out)."""
    return " > ".join(part for part in (title, *heading_path) if part)


def make_chunk(
    doc: Document,
    *,
    signature: str,
    start: int,
    end: int,
    text: str,
    tokens: int,
    heading_path: tuple[str, ...],
    header: str,
    flags: Iterable[str] = (),
    overlap_tokens: int = 0,
) -> Chunk:
    """Build a chunk: ids, embed text and metadata are decided here, once, for every chunker."""
    metadata: dict[str, Any] = {k: v for k, v in doc.metadata.items() if k != "pages"}
    if "pages" in doc.metadata:
        metadata["pages"] = page_numbers(doc.metadata, start, end)
    metadata["tokens"] = tokens
    metadata["overlap_tokens"] = overlap_tokens
    for flag in sorted(set(flags)):
        metadata[flag] = True
    return Chunk(
        chunk_id=stable_id(doc.doc_id, signature, start, end),
        doc_id=doc.doc_id,
        text=text,
        embed_text=f"{header}\n\n{text}" if header else text,
        start=start,
        end=end,
        heading_path=heading_path,
        metadata=_frozen(metadata),
    )


def _frozen(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return dict(metadata)
