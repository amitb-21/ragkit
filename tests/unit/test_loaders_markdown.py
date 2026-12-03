"""Tests for the Markdown loader."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.ingest.loaders.markdown import MarkdownLoader
from ragkit.models import Document
from ragkit.ports import Loader


def load_one(path: Path) -> Document:
    docs = list(MarkdownLoader().load(str(path)))
    assert len(docs) == 1
    return docs[0]


def load_text(tmp_path: Path, text: str, name: str = "doc.md") -> Document:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="")
    return load_one(path)


def block_texts(doc: Document, heading_path: tuple[str, ...]) -> list[tuple[str, str]]:
    (section,) = [s for s in doc.sections if s.heading_path == heading_path]
    return [(b.kind, doc.text[b.start : b.end]) for b in section.blocks]


def test_handbook_metadata_title_and_front_matter(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "handbook.md")
    assert doc.title == "HR Handbook"
    assert doc.metadata["owner"] == "HR"
    assert doc.metadata["acl"] == ["hr", "all-staff"]
    assert doc.metadata["effective"] == "2025-01-01"
    assert "title" not in doc.metadata
    assert doc.metadata["format"] == "markdown"
    assert doc.doc_id.endswith("handbook.md")
    assert "owner:" not in doc.text
    assert "acl:" not in doc.text
    assert doc.text.startswith("# HR Handbook")  # no front-matter delimiter left at the top


def test_heading_paths_are_correct(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "handbook.md")
    assert [s.heading_path for s in doc.sections] == [
        (),
        ("Leave Policy",),
        ("Leave Policy", "Sick Leave"),
        ("Leave Policy", "Bereavement Leave"),
        ("Leave Policy", "Holidays"),
        ("Remote Work",),
    ]


def test_block_kinds_and_spans_in_sick_leave(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "handbook.md")
    blocks = block_texts(doc, ("Leave Policy", "Sick Leave"))
    assert [kind for kind, _ in blocks] == [
        "paragraph",
        "paragraph",
        "list",
        "table",
        "paragraph",
        "code",
    ]
    by_kind = dict(blocks)
    assert blocks[0][1].startswith("Sick leave over 2 days needs a medical certificate")
    assert blocks[0][1].endswith("discharge summary is enough.")
    assert by_kind["list"].startswith("1. Tell your manager")
    assert by_kind["list"].endswith("return date by email.")
    assert by_kind["list"].count("\n") == 2
    assert by_kind["table"].startswith("| Leave type |")
    assert by_kind["table"].endswith("| Manager approval |")
    assert by_kind["code"].startswith("```bash")
    assert by_kind["code"].endswith("```")
    assert "hrctl leave balance --type sick" in by_kind["code"]
    assert "hrctl leave apply --type sick --days 3" in by_kind["code"]
    assert "\n\n" in by_kind["code"]  # the blank line inside the fence stays inside one block


def test_tables_keep_their_header_and_lists_their_lead_in(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "handbook.md")
    (section,) = [s for s in doc.sections if s.heading_path[-1:] == ("Sick Leave",)]
    table = next(b for b in section.blocks if b.kind == "table")
    lst = next(b for b in section.blocks if b.kind == "list")
    assert table.header == "| Leave type | Days per year | Certificate needed |"
    assert lst.header == "To apply for sick leave:"
    assert section.blocks[0].header == ""


def test_text_before_the_first_heading_has_an_empty_path(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "handbook.md")
    assert block_texts(doc, ()) == [
        ("paragraph", "Welcome to the handbook. It explains leave, remote work and expenses.")
    ]


def test_every_block_slices_to_its_text(
    docs_dir: Path, assert_valid_document: Callable[[Document], None]
) -> None:
    assert_valid_document(load_one(docs_dir / "handbook.md"))


def test_cosmetically_different_files_hash_the_same(docs_dir: Path, tmp_path: Path) -> None:
    original = (docs_dir / "handbook.md").read_text(encoding="utf-8")
    cosmetic = original
    cosmetic = cosmetic.replace(
        "| ---------- | ------------- | ------------------ |", "|---|---|---|"
    )
    cosmetic = cosmetic.replace("Sick leave | 12            |", "Sick leave | 12 |")
    cosmetic = cosmetic.replace("Welcome to the", "Welcome  to\u00a0the")
    cosmetic = cosmetic.replace("### Holidays\n", "### Holidays   \n\n\n")
    cosmetic = cosmetic.replace("\n", "\r\n")
    cosmetic = unicodedata.normalize("NFD", cosmetic) + "\r\n\r\n\r\n"
    assert cosmetic != original
    a = load_text(tmp_path, original, "a.md")
    b = load_text(tmp_path, cosmetic, "b.md")
    assert a.text == b.text
    assert a.content_hash == b.content_hash


def test_real_changes_change_the_hash(tmp_path: Path) -> None:
    a = load_text(tmp_path, "# T\n\nHello world.\n", "a.md")
    b = load_text(tmp_path, "# T\n\nHello there.\n", "b.md")
    assert a.content_hash != b.content_hash


def test_acl_metadata_is_part_of_the_hash(tmp_path: Path) -> None:
    a = load_text(tmp_path, "---\nacl: [hr]\n---\n\nHello.\n", "a.md")
    b = load_text(tmp_path, "---\nacl: [eng]\n---\n\nHello.\n", "b.md")
    assert a.text == b.text
    assert a.content_hash != b.content_hash


def test_loading_twice_gives_equal_documents(docs_dir: Path) -> None:
    assert load_one(docs_dir / "handbook.md") == load_one(docs_dir / "handbook.md")


def test_headings_inside_code_fences_are_not_headings(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "# T\n\n## Real\n\n```\n# not a heading\n## nor this\n```\n")
    assert [s.heading_path for s in doc.sections] == [("Real",)]
    assert block_texts(doc, ("Real",)) == [("code", "```\n# not a heading\n## nor this\n```")]


def test_unclosed_fence_runs_to_end_of_file(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "## A\n\n```py\nx = 1\n\ny = 2\n")
    assert block_texts(doc, ("A",)) == [("code", "```py\nx = 1\n\ny = 2")]


def test_front_matter_title_wins_and_h1_stays_in_path(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "---\ntitle: From Front Matter\n---\n\n# Chapter\n\nText here.\n")
    assert doc.title == "From Front Matter"
    assert [s.heading_path for s in doc.sections] == [("Chapter",)]


def test_only_the_first_h1_is_the_title(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "# Title\n\nIntro.\n\n# Second\n\nMore.\n\n## Sub\n\nDeep.\n")
    assert doc.title == "Title"
    assert [s.heading_path for s in doc.sections] == [(), ("Second",), ("Second", "Sub")]


def test_no_h1_means_empty_title_and_headings_start_the_path(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "## A\n\nText.\n\n### B\n\nMore.\n")
    assert doc.title == ""
    assert [s.heading_path for s in doc.sections] == [("A",), ("A", "B")]


def test_heading_level_going_back_up_pops_the_path(tmp_path: Path) -> None:
    text = "## A\n\n### B\n\n#### C\n\nc text.\n\n### D\n\nd text.\n\n## E\n\ne text.\n"
    doc = load_text(tmp_path, text)
    assert [s.heading_path for s in doc.sections] == [("A", "B", "C"), ("A", "D"), ("E",)]


def test_sections_without_body_are_not_emitted(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "## Parent\n\n### Child\n\nBody.\n\n### Empty\n\n### Last\n\nEnd.\n")
    assert [s.heading_path for s in doc.sections] == [("Parent", "Child"), ("Parent", "Last")]


def test_lists_include_nested_and_continuation_lines(tmp_path: Path) -> None:
    text = "## A\n\n- one\n  continues here\n  - nested\n- two\n\nAfter the list.\n"
    doc = load_text(tmp_path, text)
    assert block_texts(doc, ("A",)) == [
        ("list", "- one\n  continues here\n  - nested\n- two"),
        ("paragraph", "After the list."),
    ]


def test_paragraph_lines_stay_in_one_block(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "## A\n\nline one\nline two\n\nnext\n")
    assert block_texts(doc, ("A",)) == [("paragraph", "line one\nline two"), ("paragraph", "next")]


def test_empty_file_gives_a_document_without_sections(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "")
    assert doc.text == ""
    assert doc.sections == ()
    assert doc.content_hash


def test_invalid_utf8_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.md"
    path.write_bytes(b"# T\n\n\xff\xfe broken\n")
    with pytest.raises(ValueError, match=r"bad\.md.*UTF-8"):
        list(MarkdownLoader().load(str(path)))


def test_can_load_by_extension_or_mime() -> None:
    loader = MarkdownLoader()
    assert loader.can_load("notes.md", None)
    assert loader.can_load("NOTES.MARKDOWN", None)
    assert loader.can_load("no-extension", "text/markdown")
    assert not loader.can_load("page.html", None)
    assert not loader.can_load("page.html", "text/html")


def test_registered_and_satisfies_the_loader_port() -> None:
    made = registry.create("loader", {"type": "markdown"})
    assert isinstance(made, MarkdownLoader)
    assert isinstance(made, Loader)


def test_sections_record_where_their_heading_line_starts(docs_dir: Path) -> None:
    doc = load_one(docs_dir / "handbook.md")
    by_path = {s.heading_path: s for s in doc.sections}
    sick = by_path[("Leave Policy", "Sick Leave")]
    assert doc.text[sick.heading_start :].startswith("### Sick Leave\n\n")
    assert sick.heading_start < sick.start
    assert doc.text[sick.heading_start : sick.start].strip() == "### Sick Leave"
    assert by_path[()].heading_start == 0  # the title line "# HR Handbook" opens that section
    assert doc.text[: by_path[()].start].strip() == "# HR Handbook"


def test_text_before_any_heading_has_no_heading_start(tmp_path: Path) -> None:
    doc = load_text(tmp_path, "Intro words here.\n\n## A\n\nBody.\n")
    assert doc.sections[0].heading_path == ()
    assert doc.sections[0].heading_start == -1
    assert doc.sections[1].heading_start == doc.text.index("## A")
