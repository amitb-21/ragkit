"""Tests for the HTML loader."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.ingest.loaders.html import HtmlLoader
from ragkit.models import Document
from ragkit.ports import Loader


def load_one(path: Path) -> Document:
    docs = list(HtmlLoader().load(str(path)))
    assert len(docs) == 1
    return docs[0]


def load_html(tmp_path: Path, html: str, name: str = "page.html") -> Document:
    path = tmp_path / name
    path.write_text(html, encoding="utf-8", newline="")
    return load_one(path)


def block_texts(doc: Document, heading_path: tuple[str, ...]) -> list[tuple[str, str]]:
    (section,) = [s for s in doc.sections if s.heading_path == heading_path]
    return [(b.kind, doc.text[b.start : b.end]) for b in section.blocks]


def test_navigation_footer_scripts_and_styles_are_not_in_the_text(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "remote-work.html")
    for boilerplate in (
        "Careers portal",
        "Contact us",
        "Home",
        "Copyright",
        "Privacy policy",
        "tracking-code",
        "font-family",
    ):
        assert boilerplate not in doc.text, boilerplate
    assert "Remote work is available to all staff" in doc.text


def test_title_metadata_and_entities(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "remote-work.html")
    assert doc.title == "Remote Work Policy"
    assert doc.metadata["format"] == "html"
    assert doc.doc_id.endswith("remote-work.html")
    assert "The team lead & HR must approve it in writing." in doc.text
    assert "up to three days per week" in doc.text  # inline <b> does not break the paragraph


def test_heading_paths(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "remote-work.html")
    assert [s.heading_path for s in doc.sections] == [
        (),
        ("Eligibility",),
        ("Eligibility", "Equipment"),
        ("Security",),
    ]


def test_blocks_lists_tables_and_code(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "remote-work.html")
    assert block_texts(doc, ("Eligibility", "Equipment")) == [
        ("paragraph", "To request equipment:"),
        (
            "list",
            "- Open a ticket in the IT portal.\n"
            "- Choose a laptop or a monitor.\n"
            "  - Monitors need a desk assessment.",
        ),
        ("table", "| Item | Limit |\n| Laptop | 1 |\n| Monitor | 2 |"),
    ]
    assert block_texts(doc, ("Security",)) == [
        ("paragraph", "Always use the company VPN."),
        ("code", "vpn connect --profile corp\nvpn status"),
    ]


def test_tables_keep_their_header_and_lists_their_lead_in(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "remote-work.html")
    (section,) = [s for s in doc.sections if s.heading_path == ("Eligibility", "Equipment")]
    kinds = {b.kind: b for b in section.blocks}
    assert kinds["table"].header == "| Item | Limit |"
    assert kinds["list"].header == "To request equipment:"


def test_every_block_slices_to_its_text(
    docs_dir: Path, assert_valid_document: Callable[[Document], None]
) -> None:
    assert_valid_document(load_one(docs_dir / "remote-work.html"))


def test_ordered_lists_are_numbered(tmp_path: Path) -> None:
    doc = load_html(
        tmp_path,
        "<html><body><h2>Steps</h2><ol><li>First</li><li>Second</li></ol></body></html>",
    )
    assert block_texts(doc, ("Steps",)) == [("list", "1. First\n2. Second")]


def test_main_content_is_preferred_over_the_rest_of_the_body(tmp_path: Path) -> None:
    html = (
        "<html><body><div>Sidebar promo text</div>"
        "<main><h2>Real</h2><p>Real content.</p></main><div>Other junk</div></body></html>"
    )
    doc = load_html(tmp_path, html)
    assert "Sidebar" not in doc.text
    assert "junk" not in doc.text
    assert block_texts(doc, ("Real",)) == [("paragraph", "Real content.")]


def test_article_is_used_when_there_is_no_main(tmp_path: Path) -> None:
    html = "<html><body><aside>Ads</aside><article><p>Body text.</p></article></body></html>"
    doc = load_html(tmp_path, html)
    assert doc.text == "Body text."


def test_loose_text_and_divs_become_paragraphs(tmp_path: Path) -> None:
    html = (
        "<html><body><div>First <em>block</em></div><div><p>Second</p>tail text</div></body></html>"
    )
    doc = load_html(tmp_path, html)
    assert [doc.text[b.start : b.end] for s in doc.sections for b in s.blocks] == [
        "First block",
        "Second",
        "tail text",
    ]


def test_title_falls_back_to_first_h1(tmp_path: Path) -> None:
    doc = load_html(tmp_path, "<html><body><h1>Only H1</h1><p>Body.</p></body></html>")
    assert doc.title == "Only H1"


def test_cosmetically_different_html_hashes_the_same(tmp_path: Path) -> None:
    compact = (
        "<html><head><title>T</title></head><body><main><h2>A</h2>"
        "<p>Hello   world,\n  this is   fine.</p></main></body></html>"
    )
    spaced = (
        "<html>\r\n<head>\r\n  <title>T</title>\r\n</head>\r\n<body>\r\n  <main>\r\n"
        "    <h2>A</h2>\r\n\r\n\r\n    <p>\r\n      Hello world, this is fine.\r\n    </p>\r\n"
        "  </main>\r\n</body>\r\n</html>\r\n"
    )
    a = load_html(tmp_path, compact, "a.html")
    b = load_html(tmp_path, spaced, "b.html")
    assert a.text == b.text
    assert a.content_hash == b.content_hash


def test_can_load_by_extension_or_mime() -> None:
    loader = HtmlLoader()
    assert loader.can_load("page.html", None)
    assert loader.can_load("page.HTM", None)
    assert loader.can_load("page", "text/html")
    assert not loader.can_load("doc.md", None)


def test_invalid_utf8_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.html"
    path.write_bytes(b"<html><body><p>\xff\xfe</p></body></html>")
    with pytest.raises(ValueError, match=r"bad\.html.*UTF-8"):
        list(HtmlLoader().load(str(path)))


def test_registered_and_satisfies_the_loader_port() -> None:
    made = registry.create("loader", {"type": "html"})
    assert isinstance(made, HtmlLoader)
    assert isinstance(made, Loader)


def test_sections_record_where_their_heading_text_starts(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "remote-work.html")
    by_path = {s.heading_path: s for s in doc.sections}
    equipment = by_path[("Eligibility", "Equipment")]
    assert doc.text[equipment.heading_start : equipment.start].strip() == "Equipment"
    assert by_path[()].heading_start == 0  # the h1 title opens the first section
