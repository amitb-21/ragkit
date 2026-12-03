"""Tests for the PDF loader and page-number lookup."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.ingest.loaders.pdf import PdfLoader
from ragkit.ingest.pages import page_numbers
from ragkit.models import Document
from ragkit.ports import Loader


def load_one(path: Path) -> Document:
    docs = list(PdfLoader().load(str(path)))
    assert len(docs) == 1
    return docs[0]


def paragraphs(doc: Document) -> list[str]:
    return [doc.text[b.start : b.end] for s in doc.sections for b in s.blocks]


def test_paragraphs_come_from_vertical_gaps_and_soft_wraps_are_joined(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "expenses.pdf")
    assert paragraphs(doc) == [
        "Expense Policy",
        "Employees may claim travel expenses when the trip was approved in advance by "
        "their manager.",
        "Meals are reimbursed up to 40 euros per day.",
        "Receipts must be uploaded within 30 days of the trip, unless the employee was "
        "on leave, in which case the deadline moves to 30 days after returning.",
        "Questions go to the finance team.",
    ]
    assert all(b.kind == "paragraph" for s in doc.sections for b in s.blocks)
    assert [s.heading_path for s in doc.sections] == [()]


def test_page_numbers_are_recorded_in_metadata(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "expenses.pdf")
    pages = doc.metadata["pages"]
    assert [p["page"] for p in pages] == [1, 2]
    assert doc.metadata["page_count"] == 2
    assert doc.metadata["format"] == "pdf"
    assert doc.text[pages[0]["start"] : pages[0]["end"]].startswith("Expense Policy")
    assert doc.text[pages[1]["start"] : pages[1]["end"]].startswith("Receipts must")
    assert doc.text[pages[1]["start"] : pages[1]["end"]].endswith("finance team.")
    assert pages[0]["end"] <= pages[1]["start"]


def test_page_numbers_for_spans(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "expenses.pdf")
    first = doc.text.index("Meals")
    second = doc.text.index("Receipts")
    assert page_numbers(doc.metadata, first, first + 10) == [1]
    assert page_numbers(doc.metadata, second, second + 10) == [2]
    assert page_numbers(doc.metadata, first, second + 10) == [1, 2]
    assert page_numbers({}, 0, 5) == []


def test_every_block_slices_to_its_text(
    docs_dir: Path, assert_valid_document: Callable[[Document], None]
) -> None:
    assert_valid_document(load_one(docs_dir / "expenses.pdf"))


def test_loading_twice_gives_equal_documents(docs_dir: Path) -> None:
    assert load_one(docs_dir / "expenses.pdf") == load_one(docs_dir / "expenses.pdf")


def test_corrupt_pdf_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(ValueError, match=r"broken\.pdf"):
        list(PdfLoader().load(str(path)))


def test_can_load_by_extension_or_mime() -> None:
    loader = PdfLoader()
    assert loader.can_load("a.pdf", None)
    assert loader.can_load("noext", "application/pdf")
    assert not loader.can_load("a.md", None)


def test_registered_and_satisfies_the_loader_port() -> None:
    made = registry.create("loader", {"type": "pdf"})
    assert isinstance(made, PdfLoader)
    assert isinstance(made, Loader)
