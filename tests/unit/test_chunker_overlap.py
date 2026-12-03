"""Tests for the overlap rule between consecutive chunks of one section."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.models import Chunk, Document


def chunker(**kw: object) -> StructureAwareChunker:
    params: dict[str, object] = {
        "tokenizer": "words",
        "max_tokens": 55,
        "min_tokens": 0,
        "overlap_tokens": 10,
    }
    params.update(kw)
    return StructureAwareChunker(**params)  # type: ignore[arg-type]


def start_of(doc: Document, needle: str) -> int:
    return doc.text.index(needle)


def test_a_short_last_paragraph_is_repeated_whole(
    load_md: Callable[[str], Document], gen: type
) -> None:
    a, b, c = gen.para("A", 3), gen.para("B", 1, 8), gen.para("C", 3)  # 30, 8, 30 tokens
    doc = load_md(f"## S\n\n{a}\n\n{b}\n\n{c}\n")
    chunks = chunker(max_tokens=45).split(doc)
    assert len(chunks) == 2
    assert chunks[1].start == start_of(doc, "Bs1 ")
    assert chunks[1].text == f"{b}\n\n{c}"
    assert chunks[1].metadata["overlap_tokens"] == 8
    assert chunks[1].metadata["tokens"] == 38


def test_the_last_two_sentences_are_used_when_they_fit_the_cap(
    load_md: Callable[[str], Document], gen: type
) -> None:
    x, y = gen.para("X", 3), gen.para("Y", 3)  # 30 tokens each, sentences of 10
    doc = load_md(f"## S\n\n{x}\n\n{y}\n")
    chunks = chunker(overlap_tokens=24).split(doc)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("Xs2 ")
    assert chunks[1].metadata["overlap_tokens"] == 20


def test_when_two_sentences_exceed_the_cap_only_the_last_sentence_is_used(
    load_md: Callable[[str], Document], gen: type
) -> None:
    x, y = gen.para("X", 3), gen.para("Y", 3)
    doc = load_md(f"## S\n\n{x}\n\n{y}\n")
    chunks = chunker(overlap_tokens=15).split(doc)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("Xs3 ")
    assert chunks[1].metadata["overlap_tokens"] == 10


def test_when_even_the_last_sentence_exceeds_the_cap_there_is_no_overlap(
    load_md: Callable[[str], Document], gen: type
) -> None:
    x, y = gen.para("X", 3), gen.para("Y", 3)
    doc = load_md(f"## S\n\n{x}\n\n{y}\n")
    chunks = chunker(overlap_tokens=8).split(doc)
    assert len(chunks) == 2
    assert chunks[1].start == start_of(doc, "Ys1 ")
    assert chunks[1].metadata["overlap_tokens"] == 0


def test_a_single_long_sentence_paragraph_gives_no_overlap(
    load_md: Callable[[str], Document], gen: type
) -> None:
    long_one = gen.sentence("L", 30)
    doc = load_md(f"## S\n\n{long_one}\n\n{gen.para('Y', 3)}\n")
    chunks = chunker(max_tokens=55).split(doc)
    assert chunks[1].start == start_of(doc, "Ys1 ")


def test_overlap_none_disables_it(load_md: Callable[[str], Document], gen: type) -> None:
    a, b, c = gen.para("A", 3), gen.para("B", 1, 8), gen.para("C", 3)
    doc = load_md(f"## S\n\n{a}\n\n{b}\n\n{c}\n")
    chunks = chunker(max_tokens=45, overlap="none").split(doc)
    assert chunks[1].start == start_of(doc, "Cs1 ")
    assert [c.metadata["overlap_tokens"] for c in chunks] == [0, 0]


def test_overlap_is_dropped_when_it_would_push_the_chunk_over_the_limit(
    load_md: Callable[[str], Document], gen: type
) -> None:
    x, z = gen.para("X", 3), gen.para("Z", 5)  # 30 and 50 tokens
    doc = load_md(f"## S\n\n{x}\n\n{z}\n")
    chunks = chunker(max_tokens=55).split(doc)
    assert len(chunks) == 2
    assert chunks[1].start == start_of(doc, "Zs1 ")  # 10 + 50 would exceed 55
    assert chunks[1].metadata["tokens"] == 50


@pytest.mark.parametrize(
    "last_block",
    [
        "\n".join(f"- item{k} a b c d" for k in range(1, 5)),  # list, 24 tokens
        "| h1 | h2 |\n| --- | --- |\n| a1 | b1 |\n| a2 | b2 |",  # table, 20 tokens
        "```\nl1 a b c\nl2 a b c\n```",  # code, 10 tokens
    ],
    ids=["list", "table", "code"],
)
def test_lists_tables_and_code_never_produce_overlap(
    load_md: Callable[[str], Document], gen: type, last_block: str
) -> None:
    a, p = gen.para("A", 3), gen.para("P", 3)
    doc = load_md(f"## S\n\n{a}\n\n{last_block}\n\n{p}\n")
    chunks = chunker(max_tokens=55, overlap_tokens=60).split(doc)
    assert len(chunks) == 2
    assert chunks[1].start == start_of(doc, "Ps1 ")
    assert chunks[1].metadata["overlap_tokens"] == 0


def test_overlap_never_crosses_a_section_boundary(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## First\n\n{gen.para('A', 3)}\n\n{gen.para('B', 3)}\n\n"
        f"## Second\n\n{gen.para('C', 3)}\n\n{gen.para('D', 3)}\n"
    )
    doc = load_md(text)
    chunks = chunker(overlap_tokens=60).split(doc)
    second = [c for c in chunks if c.heading_path == ("Second",)]
    assert second[0].start == start_of(doc, "Cs1 ")
    for c in chunks:
        assert not ("Bs" in c.text and "Cs" in c.text)


def test_the_cap_is_never_exceeded_and_chunks_stay_contiguous_slices(
    load_md: Callable[[str], Document], gen: type
) -> None:
    paragraphs = [gen.para(f"Q{k}", 2 + k % 3) for k in range(12)]
    doc = load_md("## S\n\n" + "\n\n".join(paragraphs) + "\n")
    for cap in (0, 5, 10, 20, 60):
        chunks: list[Chunk] = chunker(overlap_tokens=cap, max_tokens=70).split(doc)
        assert all(c.metadata["overlap_tokens"] <= cap for c in chunks)
        assert all(c.text == doc.text[c.start : c.end] for c in chunks)
