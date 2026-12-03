"""Map character spans of a document to PDF page numbers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def page_numbers(metadata: Mapping[str, Any], start: int, end: int) -> list[int]:
    """Page numbers whose text overlaps ``[start, end)``; empty if the document has no pages.

    ``metadata["pages"]`` is the list of ``{"page", "start", "end"}`` entries a PDF loader records.
    """
    found: list[int] = []
    for page in metadata.get("pages", ()):
        p_start, p_end = page["start"], page["end"]
        if p_start == p_end:
            continue
        overlaps = p_start < end and start < p_end if end > start else p_start <= start < p_end
        if overlaps:
            found.append(int(page["page"]))
    return found
