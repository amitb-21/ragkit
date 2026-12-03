"""PDF loader (pypdf): text page by page, page spans recorded in metadata.

Paragraph ends come from blank lines in pypdf's layout-mode text, which appear where there is
extra vertical space; lines inside a paragraph are joined with a single space. Headings and
tables are not detected (a layout-aware parser is needed, design section 25), so a PDF is one
section of paragraph blocks. A paragraph that runs over a page break (the previous page ends
without sentence-ending punctuation and the next page starts lowercase) becomes one block whose
span includes the page break. Scanned PDFs need OCR and are out of scope.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pypdf import PdfReader

from ragkit.ingest.loaders._common import (
    Event,
    doc_id_for,
    has_extension,
    make_document,
    sections_from_events,
)
from ragkit.ingest.normalize import normalize_text
from ragkit.models import Block, Document
from ragkit.registry import register

_SENTENCE_END = ".!?" + chr(0x2026) + chr(0x3002) + chr(0xFF01) + chr(0xFF1F)
_CLOSERS = "\"')]}" + chr(0x201D) + chr(0x2019) + chr(0xBB)


def continues_on_next_page(previous: str, following: str) -> bool:
    """Does ``following`` (a page's first paragraph) continue ``previous`` (the page before's last)?

    True when the previous text ends without sentence-ending punctuation (closing quotes and
    brackets are ignored) and the next text starts with a lowercase letter.
    """
    tail = previous.rstrip().rstrip(_CLOSERS).rstrip()
    head = following.lstrip()
    return bool(tail) and bool(head) and tail[-1] not in _SENTENCE_END and head[0].islower()


def _page_paragraphs(page_text: str) -> list[str]:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in normalize_text(page_text).split("\n"):
        stripped = " ".join(line.split())
        if stripped:
            current.append(stripped)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return paragraphs


@register("loader", "pdf")
class PdfLoader:
    def can_load(self, path: str, mime: str | None) -> bool:
        return has_extension(path, (".pdf",)) or mime == "application/pdf"

    def load(self, path: str) -> Iterable[Document]:
        doc_id = doc_id_for(path)
        try:
            reader = PdfReader(path)
            page_texts = [page.extract_text(extraction_mode="layout") for page in reader.pages]
            raw_title = reader.metadata.title if reader.metadata is not None else None
        except Exception as exc:  # pypdf raises many error types for unreadable files
            raise ValueError(f"{path}: cannot read PDF ({exc})") from exc

        parts: list[str] = []
        events: list[Event] = []
        pages: list[dict[str, int]] = []
        length = 0
        previous_page_last: str | None = None  # last paragraph of the previous page, if any
        for number, page_text in enumerate(page_texts, start=1):
            page_paragraphs = _page_paragraphs(page_text)
            page_start = length + 2 if parts else 0
            page_end = page_start
            for index, paragraph in enumerate(page_paragraphs):
                start = length + 2 if parts else 0
                parts.append(paragraph)
                length = start + len(paragraph)
                last_block = events[-1] if events else None
                if (
                    index == 0
                    and previous_page_last is not None
                    and isinstance(last_block, Block)
                    and continues_on_next_page(previous_page_last, paragraph)
                ):
                    # Same paragraph: one block from its old start to the new end. The page
                    # break (blank line) between the two parts stays inside the span.
                    events[-1] = Block("paragraph", last_block.start, length)
                else:
                    events.append(Block("paragraph", start, length))
                page_end = length
            previous_page_last = page_paragraphs[-1] if page_paragraphs else None
            pages.append({"page": number, "start": page_start, "end": page_end})

        text = "\n\n".join(parts)
        title = normalize_text(raw_title) if isinstance(raw_title, str) else ""
        metadata: dict[str, Any] = {
            "source": doc_id,
            "format": "pdf",
            "page_count": len(page_texts),
            "pages": pages,
        }
        sections = sections_from_events(text, events, skip_first_h1=False)
        yield make_document(doc_id, text, title, metadata, sections)
