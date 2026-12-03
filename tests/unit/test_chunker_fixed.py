"""Tests for the fixed-window baseline chunker."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.config import AppConfig
from ragkit.ingest.chunkers.fixed import FixedWindowChunker
from ragkit.ingest.loaders.plaintext import plaintext_document
from ragkit.models import Document
from ragkit.ports import Chunker

TINY = str(Path(__file__).resolve().parents[1] / "fixtures" / "tokenizers" / "tiny-wordpiece.json")


def fixed(**kw: object) -> FixedWindowChunker:
    params: dict[str, object] = {"tokenizer": "words", "max_tokens": 100, "overlap_tokens": 20}
    params.update(kw)
    return FixedWindowChunker(**params)  # type: ignore[arg-type]


def numbered(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_windows_have_the_requested_size_and_overlap() -> None:
    doc = plaintext_document("d", numbered(1000), title="T")
    chunks = fixed().split(doc)
    assert len(chunks) == 13
    sizes = [c.metadata["tokens"] for c in chunks]
    assert sizes[:-1] == [100] * 12
    assert sizes[-1] == 40
    for left, right in itertools.pairwise(chunks):
        assert left.text.split()[-20:] == right.text.split()[:20]


def test_the_windows_cover_the_whole_text_and_are_exact_slices() -> None:
    doc = plaintext_document("d", numbered(1000))
    chunks = fixed().split(doc)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(doc.text)
    assert all(c.text == doc.text[c.start : c.end] for c in chunks)
    for left, right in itertools.pairwise(chunks):
        assert right.start <= left.end


def test_embed_text_is_the_title_then_the_text_with_no_heading_path() -> None:
    titled = fixed().split(plaintext_document("d", numbered(30), title="My Doc"))
    assert titled[0].embed_text == "My Doc\n\n" + titled[0].text
    assert titled[0].heading_path == ()
    untitled = fixed().split(plaintext_document("d", numbered(30)))
    assert untitled[0].embed_text == untitled[0].text


def test_structure_is_ignored() -> None:
    text = "First section words.\n\nSecond paragraph words here."
    doc = plaintext_document("d", text)
    (chunk,) = fixed(max_tokens=50).split(doc)
    assert chunk.text == doc.text  # one window across the paragraph break


def test_ids_are_stable_and_depend_on_settings() -> None:
    doc = plaintext_document("d", numbered(300))
    a, b = fixed().split(doc), fixed().split(doc)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)
    other = fixed(max_tokens=90).split(doc)
    assert {c.chunk_id for c in a}.isdisjoint({c.chunk_id for c in other})


def test_metadata_is_copied_like_the_structure_aware_chunker() -> None:
    doc = plaintext_document("d", numbered(10), metadata={"acl": ["hr"], "pages": []})
    (chunk,) = fixed().split(doc)
    assert chunk.metadata["acl"] == ["hr"]
    assert chunk.metadata["tokens"] == 10


def test_empty_documents_give_no_chunks() -> None:
    assert fixed().split(Document(doc_id="d", text="")) == []


def test_zero_overlap_gives_adjacent_windows() -> None:
    chunks = fixed(overlap_tokens=0).split(plaintext_document("d", numbered(250)))
    assert [c.metadata["tokens"] for c in chunks] == [100, 100, 50]
    assert " ".join(c.text for c in chunks) == numbered(250)


def test_wordpiece_windows_never_cut_inside_a_word() -> None:
    text = " ".join(["unbelievable hello, world."] * 40)
    doc = plaintext_document("d", text)
    chunks = fixed(tokenizer=TINY, max_tokens=25, overlap_tokens=5).split(doc)
    assert len(chunks) > 3
    for c in chunks:
        assert c.start == 0 or doc.text[c.start - 1].isspace()
        assert c.end == len(doc.text) or doc.text[c.end].isspace()
        assert c.metadata["tokens"] <= 25


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        fixed(max_tokens=0)
    with pytest.raises(ValueError, match="overlap_tokens"):
        fixed(max_tokens=50, overlap_tokens=50)


def test_registered_satisfies_the_port_and_builds_from_config() -> None:
    spec = AppConfig().chunker_spec()
    spec.update(type="fixed", tokenizer="words")
    made = registry.create("chunker", spec)
    assert isinstance(made, FixedWindowChunker)
    assert isinstance(made, Chunker)
