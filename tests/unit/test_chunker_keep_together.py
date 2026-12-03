"""Tests for keep-together units (e.g. legal clauses) and their size cap."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.models import Chunk, Document

CLAUSE = r"Clause \d+"


def chunker(**kw: object) -> StructureAwareChunker:
    params: dict[str, object] = {
        "tokenizer": "words",
        "max_tokens": 50,
        "min_tokens": 0,
        "overlap": "none",
        "keep_together": [CLAUSE],
        "keep_together_max_tokens": 100,
    }
    params.update(kw)
    return StructureAwareChunker(**params)  # type: ignore[arg-type]


def clause(n: int, tokens: int, gen: type) -> str:
    return f"Clause {n} " + gen.words(tokens - 2, f"c{n}w")


def flags(chunk: Chunk) -> set[str]:
    return {
        k for k in ("oversize_unit", "oversize_unit_split", "hard_split") if chunk.metadata.get(k)
    }


def test_a_unit_over_max_tokens_but_under_the_cap_stays_whole_in_its_own_chunk(
    load_md: Callable[[str], Document], gen: type
) -> None:
    blocks = [
        gen.words(20, "i"),
        clause(1, 30, gen),
        gen.words(30, "s1w"),
        clause(2, 30, gen),
        gen.words(30, "s2w"),
    ]
    doc = load_md("## Terms\n\n" + "\n\n".join(blocks) + "\n")
    chunks = chunker().split(doc)
    assert [c.metadata["tokens"] for c in chunks] == [20, 60, 60]
    assert [flags(c) for c in chunks] == [set(), {"oversize_unit"}, {"oversize_unit"}]
    assert chunks[1].text.startswith("Clause 1 ") and "s1w30" in chunks[1].text
    assert chunks[2].text.startswith("Clause 2 ") and "s2w30" in chunks[2].text


def test_small_units_pack_together_like_ordinary_blocks(
    load_md: Callable[[str], Document], gen: type
) -> None:
    blocks = [clause(k, 20, gen) for k in range(1, 5)]
    doc = load_md("## Terms\n\n" + "\n\n".join(blocks) + "\n")
    chunks = chunker().split(doc)
    assert [c.metadata["tokens"] for c in chunks] == [40, 40]
    assert all(not flags(c) for c in chunks)


def test_a_single_block_unit_between_max_and_cap_is_not_split(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = load_md("## Terms\n\n" + clause(1, 70, gen) + "\n")
    (chunk,) = chunker().split(doc)
    assert chunk.metadata["tokens"] == 70
    assert flags(chunk) == {"oversize_unit"}


def test_a_unit_above_the_cap_splits_only_at_block_boundaries(
    load_md: Callable[[str], Document], gen: type
) -> None:
    blocks = [clause(1, 30, gen)] + [gen.words(30, f"b{k}w") for k in range(1, 9)]
    doc = load_md("## Terms\n\n" + "\n\n".join(blocks) + "\n")  # unit = 9 blocks = 270 tokens
    chunks = chunker().split(doc)
    (section,) = doc.sections
    block_spans = {(b.start, b.end) for b in section.blocks}
    assert len(chunks) == 9
    assert all((c.start, c.end) in block_spans for c in chunks), "never mid-block"
    assert all(flags(c) == {"oversize_unit_split"} for c in chunks)
    assert all(c.metadata["tokens"] <= 50 for c in chunks)


def test_a_unit_that_would_swallow_the_rest_of_its_section_is_split_and_stops_at_it(
    load_md: Callable[[str], Document], gen: type
) -> None:
    section_a = "## A\n\n" + "\n\n".join(
        [clause(1, 30, gen)] + [gen.words(30, f"a{k}w") for k in range(1, 11)]
    )
    section_b = "## B\n\n" + gen.words(30, "bw") + "\n\n" + gen.words(30, "bx")
    doc = load_md(section_a + "\n\n" + section_b + "\n")
    chunks = chunker().split(doc)
    in_a = [c for c in chunks if c.heading_path == ("A",)]
    in_b = [c for c in chunks if c.heading_path == ("B",)]
    assert len(in_a) == 11
    assert all(c.metadata["tokens"] <= 50 for c in chunks)
    assert all("oversize_unit_split" in flags(c) for c in in_a)
    assert all(not flags(c) for c in in_b), "the unit does not continue into the next section"


def test_a_block_longer_than_max_inside_a_split_unit_falls_back_to_sentence_splitting(
    load_md: Callable[[str], Document], gen: type
) -> None:
    long_clause = "Clause 1 " + gen.para("L", 12)  # 2 + 120 tokens; unit is above the cap of 100
    doc = load_md("## Terms\n\n" + long_clause + "\n")
    chunks = chunker().split(doc)
    assert len(chunks) > 1
    assert all(c.metadata["tokens"] <= 50 for c in chunks)
    assert all("oversize_unit_split" in flags(c) for c in chunks)


def test_only_a_match_at_the_start_of_a_block_begins_a_unit(
    load_md: Callable[[str], Document], gen: type
) -> None:
    mid = "We refer to Clause 3 here. " + gen.words(20, "m")
    doc = load_md("## T\n\n" + mid + "\n\n" + gen.words(40, "n") + "\n")
    chunks = chunker().split(doc)
    assert all(not flags(c) for c in chunks)


def test_without_patterns_nothing_is_kept_together(
    load_md: Callable[[str], Document], gen: type
) -> None:
    blocks = [clause(1, 30, gen), gen.words(30, "s1w")]
    doc = load_md("## T\n\n" + "\n\n".join(blocks) + "\n")
    chunks = chunker(keep_together=[]).split(doc)
    assert [c.metadata["tokens"] for c in chunks] == [30, 30]


def test_invalid_patterns_and_caps_are_rejected() -> None:
    with pytest.raises(ValueError, match="keep_together"):
        chunker(keep_together=["Clause (unclosed"])
    with pytest.raises(ValueError, match="keep_together_max_tokens"):
        chunker(keep_together_max_tokens=40)  # below max_tokens
