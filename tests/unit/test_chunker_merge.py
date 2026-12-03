"""Tests for merging small sections (min_tokens) under the same parent heading."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.models import Chunk, Document


def chunker(**kw: object) -> StructureAwareChunker:
    params: dict[str, object] = {
        "tokenizer": "words",
        "max_tokens": 200,
        "min_tokens": 50,
        "overlap": "none",
        "merge_small": "any",  # these tests describe the "any" mode; "siblings" is tested below
    }
    params.update(kw)
    return StructureAwareChunker(**params)  # type: ignore[arg-type]


def paths(chunks: list[Chunk]) -> list[tuple[str, ...]]:
    return [c.heading_path for c in chunks]


def test_holidays_merges_into_bereavement_and_keeps_both_headings(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        "# Handbook\n\n## Leave Policy\n\n### Bereavement Leave\n\n"
        f"{gen.words(60, 'b')}\n\n### Holidays\n\nSee the yearly list now ok.\n"
    )
    doc = load_md(text)
    (chunk,) = chunker().split(doc)
    assert chunk.heading_path == ("Leave Policy",)
    assert chunk.embed_text.startswith("Handbook > Leave Policy\n\n### Bereavement Leave")
    assert chunk.text.startswith("### Bereavement Leave")
    assert "### Holidays\n\nSee the yearly list now ok." in chunk.text
    assert chunk.text == doc.text[chunk.start : chunk.end]
    assert chunk.metadata["tokens"] == 3 + 60 + 2 + 6 == len(chunk.text.split())
    bereavement = next(s for s in doc.sections if s.heading_path[-1] == "Bereavement Leave")
    assert chunk.start == bereavement.heading_start


def test_a_small_section_prefers_the_previous_sibling_over_the_next(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## P\n\n### A\n\n{gen.words(60, 'a')}\n\n### S\n\nsmall bit here ok.\n\n"
        f"### B\n\n{gen.words(60, 'b')}\n"
    )
    chunks = chunker().split(load_md(text))
    assert len(chunks) == 2
    assert "### A" in chunks[0].text and "### S" in chunks[0].text
    assert chunks[1].text.startswith("b1 ") or chunks[1].text.startswith("### B")
    assert "### S" not in chunks[1].text


def test_a_small_first_section_merges_into_the_next_sibling(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = f"## P\n\n### S\n\nsmall bit here ok.\n\n### B\n\n{gen.words(60, 'b')}\n"
    (chunk,) = chunker().split(load_md(text))
    assert chunk.heading_path == ("P",)
    assert chunk.text.startswith("### S")
    assert "### B" in chunk.text


def test_several_small_siblings_chain_until_the_minimum_is_reached(
    load_md: Callable[[str], Document], gen: type
) -> None:
    parts = "\n\n".join(f"### H{k}\n\n{gen.words(20, f'h{k}w')}" for k in range(1, 4))
    chunks = chunker().split(load_md(f"## P\n\n{parts}\n"))
    assert len(chunks) == 1
    assert all(f"### H{k}" in chunks[0].text for k in (1, 2, 3))
    assert chunks[0].heading_path == ("P",)


def test_sections_under_different_parents_are_not_merged(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = f"## X\n\n### a\n\n{gen.words(10, 'a')}\n\n## Y\n\n### b\n\n{gen.words(10, 'b')}\n"
    chunks = chunker().split(load_md(text))
    assert paths(chunks) == [("X", "a"), ("Y", "b")]


def test_a_section_is_not_merged_across_a_deeper_nested_section(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## P\n\n### A\n\n{gen.words(60, 'a')}\n\n#### Deep\n\n{gen.words(60, 'd')}\n\n"
        f"### S\n\nsmall bit here ok.\n"
    )
    chunks = chunker().split(load_md(text))
    assert paths(chunks) == [("P", "A"), ("P", "A", "Deep"), ("P", "S")]


def test_the_preface_and_a_parent_intro_stay_separate_small_chunks(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"Preface words here ok.\n\n## P\n\nIntro of the parent.\n\n### A\n\n{gen.words(60, 'a')}\n"
    )
    chunks = chunker().split(load_md(text))
    assert paths(chunks) == [(), ("P",), ("P", "A")]


def test_min_tokens_zero_disables_merging(load_md: Callable[[str], Document], gen: type) -> None:
    text = f"## P\n\n### A\n\n{gen.words(60, 'a')}\n\n### S\n\nsmall bit here ok.\n"
    chunks = chunker(min_tokens=0).split(load_md(text))
    assert paths(chunks) == [("P", "A"), ("P", "S")]


def test_merged_groups_still_respect_max_tokens(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = f"## P\n\n### A\n\n{gen.words(190, 'a')}\n\n### S\n\n{gen.words(20, 's')}\n"
    doc = load_md(text)
    chunks = chunker().split(doc)
    assert len(chunks) == 2
    assert all(c.metadata["tokens"] <= 200 for c in chunks)
    assert all(c.heading_path == ("P",) for c in chunks)
    assert chunks[1].text.startswith("### S")  # its heading line travels with it


# --- merge_small = "siblings" (the default) ---------------------------------------------------


def siblings(**kw: object) -> StructureAwareChunker:
    return chunker(merge_small="siblings", **kw)


def test_siblings_is_the_default_mode() -> None:
    default = StructureAwareChunker(tokenizer="words")
    assert default._merge_small == "siblings"


def test_two_small_siblings_merge_together_and_a_large_neighbour_stays_separate(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## P\n\n### Big\n\n{gen.words(80, 'g')}\n\n### Bereavement\n\n{gen.words(20, 'b')}\n\n"
        f"### Holidays\n\n{gen.words(5, 'h')}\n"
    )
    chunks = siblings().split(load_md(text))
    assert paths(chunks) == [("P", "Big"), ("P",)]
    assert "### Bereavement" in chunks[1].text and "### Holidays" in chunks[1].text
    assert "### Big" not in chunks[1].text


def test_a_small_section_with_no_small_sibling_stays_its_own_chunk(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## P\n\n### A\n\n{gen.words(60, 'a')}\n\n### S\n\nsmall bit here ok.\n\n"
        f"### B\n\n{gen.words(60, 'b')}\n"
    )
    chunks = siblings().split(load_md(text))
    assert paths(chunks) == [("P", "A"), ("P", "S"), ("P", "B")]


def test_small_siblings_combine_only_until_the_minimum_is_reached(
    load_md: Callable[[str], Document], gen: type
) -> None:
    parts = "\n\n".join(f"### H{k}\n\n{gen.words(20, f'h{k}w')}" for k in range(1, 6))
    chunks = siblings().split(load_md(f"## P\n\n{parts}\n"))
    assert len(chunks) == 2  # H1+H2+H3 reach 66 >= 50; H4+H5 stay below it
    assert all(f"### H{k}" in chunks[0].text for k in (1, 2, 3))
    assert "### H4" in chunks[1].text and "### H5" in chunks[1].text
    assert chunks[1].heading_path == ("P",)


def test_small_siblings_separated_by_a_large_section_do_not_merge(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## P\n\n### S1\n\nsmall bit here ok.\n\n### Big\n\n{gen.words(80, 'g')}\n\n"
        f"### S2\n\nanother small bit.\n"
    )
    assert paths(siblings().split(load_md(text))) == [("P", "S1"), ("P", "Big"), ("P", "S2")]


def test_small_siblings_separated_by_a_nested_section_do_not_merge(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = (
        f"## P\n\n### S1\n\nsmall bit here ok.\n\n#### Deep\n\n{gen.words(10, 'd')}\n\n"
        f"### S2\n\nanother small bit.\n"
    )
    chunks = siblings().split(load_md(text))
    assert paths(chunks) == [("P", "S1"), ("P", "S1", "Deep"), ("P", "S2")]


def test_on_the_handbook_bereavement_and_holidays_merge_and_sick_leave_stays_apart(
    docs_dir: Path, load_md: Callable[[str], Document]
) -> None:
    doc = load_md((docs_dir / "handbook.md").read_text(encoding="utf-8"))
    chunks = StructureAwareChunker(tokenizer="words").split(doc)
    assert paths(chunks) == [
        (),
        ("Leave Policy",),
        ("Leave Policy", "Sick Leave"),
        ("Leave Policy",),  # Bereavement Leave + Holidays
        ("Remote Work",),
    ]
    merged = chunks[3]
    assert merged.text.startswith("### Bereavement Leave")
    assert "### Holidays" in merged.text
    assert "Sick leave" not in merged.text
    assert "medical certificate" in chunks[2].text


def test_any_and_siblings_differ_on_the_same_document(
    load_md: Callable[[str], Document], gen: type
) -> None:
    text = f"## P\n\n### A\n\n{gen.words(60, 'a')}\n\n### S\n\nsmall bit here ok.\n"
    doc = load_md(text)
    assert len(chunker(merge_small="any").split(doc)) == 1
    assert len(chunker(merge_small="siblings").split(doc)) == 2


def test_invalid_merge_small_is_rejected() -> None:
    with pytest.raises(ValueError, match="merge_small"):
        chunker(merge_small="everything")
