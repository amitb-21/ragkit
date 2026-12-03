"""Plain-text loader and the in-memory helper used by benchmark adapters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ragkit.ingest.loaders._common import doc_id_for, has_extension, make_document, read_text
from ragkit.ingest.normalize import normalize_text
from ragkit.models import Block, Document, Section
from ragkit.registry import register


def plaintext_document(
    doc_id: str,
    text: str,
    title: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> Document:
    """A Document from raw text: one section, paragraphs split on blank lines."""
    normalized = normalize_text(text)
    blocks: list[Block] = []
    if normalized:
        position = 0
        for part in normalized.split("\n\n"):
            blocks.append(Block("paragraph", position, position + len(part)))
            position += len(part) + 2
    sections = [Section((), blocks[0].start, blocks[-1].end, tuple(blocks))] if blocks else []
    return make_document(doc_id, normalized, normalize_text(title), metadata or {}, sections)


@register("loader", "plaintext")
class PlainTextLoader:
    _EXTENSIONS = (".txt", ".text")

    def can_load(self, path: str, mime: str | None) -> bool:
        return has_extension(path, self._EXTENSIONS) or mime == "text/plain"

    def load(self, path: str) -> Iterable[Document]:
        doc_id = doc_id_for(path)
        metadata = {"source": doc_id, "format": "text"}
        yield plaintext_document(doc_id, read_text(path), metadata=metadata)
