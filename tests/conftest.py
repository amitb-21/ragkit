"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit.models import Document

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def docs_dir() -> Path:
    return FIXTURES / "docs"


def _assert_valid_document(doc: Document) -> None:
    """Structural invariants every loader must satisfy (design 8.2, rule 4: exact spans)."""
    assert doc.doc_id
    assert doc.content_hash
    text = doc.text
    previous_end = 0
    for section in doc.sections:
        assert 0 <= section.start <= section.end <= len(text), section
        assert section.start >= previous_end, "sections overlap or are out of order"
        previous_end = section.end
        cursor = section.start
        leftover: list[str] = []
        for block in section.blocks:
            assert section.start <= block.start < block.end <= section.end, (section, block)
            assert block.start >= cursor, "blocks overlap or are out of order"
            slice_ = text[block.start : block.end]
            assert slice_ == slice_.strip(), f"block span has stray whitespace: {slice_!r}"
            leftover.append(text[cursor : block.start])
            cursor = block.end
        leftover.append(text[cursor : section.end])
        assert "".join(leftover).strip() == "", "section text not covered by its blocks"
        if section.blocks:
            assert section.start == section.blocks[0].start
            assert section.end == section.blocks[-1].end


@pytest.fixture
def assert_valid_document() -> Callable[[Document], None]:
    return _assert_valid_document
