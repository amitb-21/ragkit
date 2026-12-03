"""Tests for the plain-text loader and the in-memory helper used by benchmark adapters."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ragkit import registry
from ragkit.ingest.loaders.plaintext import PlainTextLoader, plaintext_document
from ragkit.models import Document
from ragkit.ports import Loader


def test_paragraphs_are_split_on_blank_lines() -> None:
    doc = plaintext_document("d1", "First line\nsecond line.\n\nSecond paragraph.\n\n\n\nThird.")
    assert doc.text == "First line\nsecond line.\n\nSecond paragraph.\n\nThird."
    assert [doc.text[b.start : b.end] for b in doc.sections[0].blocks] == [
        "First line\nsecond line.",
        "Second paragraph.",
        "Third.",
    ]
    assert doc.sections[0].heading_path == ()
    assert len(doc.sections) == 1


def test_title_and_metadata_are_kept(assert_valid_document: Callable[[Document], None]) -> None:
    doc = plaintext_document("scifact/4983", "Body text.", title="A title", metadata={"acl": ["x"]})
    assert doc.doc_id == "scifact/4983"
    assert doc.title == "A title"
    assert doc.metadata["acl"] == ["x"]
    assert_valid_document(doc)


def test_empty_text_gives_no_sections() -> None:
    doc = plaintext_document("d", "  \n\n ")
    assert doc.text == ""
    assert doc.sections == ()


def test_cosmetic_differences_hash_the_same() -> None:
    a = plaintext_document("d", "Hello  world\nsecond\n\nnext")
    b = plaintext_document("d", "Hello  world  \r\nsecond\r\n\r\n\r\n\r\nnext\r\n")
    assert a.content_hash == b.content_hash
    assert plaintext_document("d", "Hello there").content_hash != a.content_hash
    titled = plaintext_document("d", "Hello  world\nsecond\n\nnext", title="T")
    assert titled.content_hash != a.content_hash


def test_file_loader(tmp_path: Path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("One.\n\nTwo.\n", encoding="utf-8")
    (doc,) = list(PlainTextLoader().load(str(path)))
    assert doc.text == "One.\n\nTwo."
    assert doc.metadata["format"] == "text"
    assert doc.doc_id.endswith("note.txt")


def test_can_load_by_extension_or_mime() -> None:
    loader = PlainTextLoader()
    assert loader.can_load("a.txt", None)
    assert loader.can_load("noext", "text/plain")
    assert not loader.can_load("a.pdf", None)


def test_registered_and_satisfies_the_loader_port() -> None:
    made = registry.create("loader", {"type": "plaintext"})
    assert isinstance(made, PlainTextLoader)
    assert isinstance(made, Loader)


def test_plaintext_sections_have_no_heading_line() -> None:
    doc = plaintext_document("d", "Some text.")
    assert [s.heading_start for s in doc.sections] == [-1]
