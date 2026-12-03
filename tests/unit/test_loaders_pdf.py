"""Tests for the PDF loader and page-number lookup."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.ingest.loaders.pdf import PdfLoader, continues_on_next_page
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


# --- paragraphs that run over a page break ----------------------------------------------------


@pytest.mark.parametrize(
    ("previous", "following", "expected"),
    [
        ("covers flights, trains and", "local transport.", True),
        ("The limit applies", "to everyone.", True),
        ("covers flights, trains and", "Local transport.", False),  # capital: new sentence
        ("It was approved.", "later that day.", False),  # previous ended a sentence
        ("Is it approved?", "no.", False),
        ('He said "stop!"', "and left.", False),  # closing quote after the full stop
        ("See the list (below.)", "also this.", False),
        ("covers trains and", "3 more items.", False),  # digit is not lowercase
        ("covers trains and", "", False),
        ("", "continues here.", False),
        ("covers trains and", "études continue.", True),  # non-ASCII lowercase
    ],
)
def test_continuation_rule(previous: str, following: str, expected: bool) -> None:
    assert continues_on_next_page(previous, following) is expected


def test_a_paragraph_split_over_a_page_break_is_one_block(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "split-paragraph.pdf")
    assert paragraphs(doc) == [
        "Travel Rules",
        "The reimbursement limit applies to all travel booked through the portal and covers "
        "flights, trains and\n\nlocal transport, as long as receipts are attached.",
        "Hotel stays need approval.",
        "See the annex for details",
        "Annex A lists the approved hotels.",
        "Questions go to finance.",
    ]


def test_merged_block_covers_both_pages_and_the_page_break_stays_in_the_text(
    docs_dir: Path, assert_valid_document: Callable[[Document], None]
) -> None:
    doc = load_one(docs_dir / "split-paragraph.pdf")
    assert_valid_document(doc)
    blocks = [b for s in doc.sections for b in s.blocks]
    merged = blocks[1]
    assert page_numbers(doc.metadata, merged.start, merged.end) == [1, 2]
    assert "flights, trains and\n\nlocal transport" in doc.text
    page1, page2, _page3 = doc.metadata["pages"]
    assert page1["end"] <= page2["start"]
    # The page ranges themselves are unchanged by the merge.
    assert doc.text[page2["start"] : page2["end"]].startswith("local transport")
    assert doc.text[page1["start"] : page1["end"]].endswith("trains and")
    # Untouched neighbours keep their own single page.
    for index, expected_pages in ((0, [1]), (2, [2]), (3, [2]), (4, [3]), (5, [3])):
        block = blocks[index]
        assert page_numbers(doc.metadata, block.start, block.end) == expected_pages, index


def test_an_unfinished_line_followed_by_a_capital_is_not_merged(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "split-paragraph.pdf")
    texts = paragraphs(doc)
    assert "See the annex for details" in texts
    assert "Annex A lists the approved hotels." in texts


def test_pdf_sections_have_no_heading_line(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "expenses.pdf")
    assert [s.heading_start for s in doc.sections] == [-1]
