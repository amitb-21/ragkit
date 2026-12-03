"""Tests for how oversize blocks are split (design 8.2) and for sentence splitting."""

from __future__ import annotations

import itertools
from collections.abc import Callable

from ragkit.ingest.chunkers._text import sentence_spans
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.models import Document


def chunker(**kw: object) -> StructureAwareChunker:
    params: dict[str, object] = {"tokenizer": "words", "min_tokens": 0}
    params.update(kw)
    return StructureAwareChunker(**params)  # type: ignore[arg-type]


# --- sentence splitting -----------------------------------------------------------------------


def spans_text(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]


def test_sentences_split_at_terminal_punctuation_before_a_capital_or_digit() -> None:
    assert spans_text("One is here. Two is next! Is three? 4 follows.") == [
        "One is here.",
        "Two is next!",
        "Is three?",
        "4 follows.",
    ]


def test_no_split_before_lowercase_or_inside_numbers() -> None:
    assert spans_text("It costs 3.5 euros. then more text") == [
        "It costs 3.5 euros. then more text"
    ]


def test_quotes_and_brackets_after_the_full_stop_belong_to_the_sentence() -> None:
    assert spans_text('He said "Stop." Then he left (quickly.) Next one.') == [
        'He said "Stop."',
        "Then he left (quickly.)",
        "Next one.",
    ]


def test_newlines_count_as_whitespace_between_sentences() -> None:
    assert spans_text("First one.\nSecond one.") == ["First one.", "Second one."]


def test_abbreviations_are_not_recognised_known_limitation() -> None:
    # Documented in docs/decisions.md: "e.g. Section 3" splits. Revisit if benchmarks point here.
    assert spans_text("See e.g. Section 3 for details.") == ["See e.g.", "Section 3 for details."]


def test_text_without_punctuation_is_one_sentence() -> None:
    assert spans_text("no punctuation here at all") == ["no punctuation here at all"]
    assert sentence_spans("") == []


# --- paragraphs -------------------------------------------------------------------------------


def test_oversize_paragraph_splits_on_sentences_with_one_sentence_overlap(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = load_md(f"## A\n\n{gen.para('P', 6)}\n")
    chunks = chunker(max_tokens=25).split(doc)
    assert [c.metadata["tokens"] for c in chunks] == [20, 20, 20, 20, 20]
    firsts = [c.text.split()[0] for c in chunks]
    assert firsts == ["Ps1", "Ps2", "Ps3", "Ps4", "Ps5"]
    for left, right in itertools.pairwise(chunks):
        assert left.text.split()[10] == right.text.split()[0]  # last sentence repeated
    assert all(c.text == doc.text[c.start : c.end] for c in chunks)
    assert not any(c.metadata.get("hard_split") for c in chunks)


def test_oversize_paragraph_without_overlap_setting_has_no_repeated_sentences(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = load_md(f"## A\n\n{gen.para('P', 6)}\n")
    chunks = chunker(max_tokens=25, overlap="none").split(doc)
    assert [c.text.split()[0] for c in chunks] == ["Ps1", "Ps3", "Ps5"]


def test_a_single_sentence_longer_than_the_limit_is_hard_split_at_token_boundaries(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = load_md(f"## A\n\n{gen.words(60)}\n")
    chunks = chunker(max_tokens=25).split(doc)
    assert [c.metadata["tokens"] for c in chunks] == [25, 25, 10]
    assert all(c.metadata["hard_split"] is True for c in chunks)
    assert " ".join(c.text for c in chunks) == gen.words(60)


# --- lists ------------------------------------------------------------------------------------


def list_md(n: int) -> str:
    return "\n".join(f"- item{k} a b c" for k in range(1, n + 1))  # 5 tokens per item


def test_oversize_list_splits_between_items_and_repeats_the_lead_in(
    load_md: Callable[[str], Document],
) -> None:
    doc = load_md(f"## A\n\nTo apply:\n\n{list_md(6)}\n")
    chunks = chunker(max_tokens=20).split(doc)
    assert len(chunks) == 2
    first, second = chunks
    assert first.text.startswith("To apply:\n\n- item1")
    assert first.text.endswith("- item3 a b c")
    assert second.text == "To apply:\n- item4 a b c\n- item5 a b c\n- item6 a b c"
    assert second.metadata["repeated_prefix"] is True
    assert "repeated_prefix" not in first.metadata
    assert second.metadata["tokens"] == 17
    assert doc.text[second.start : second.end].startswith("- item4")


def test_oversize_list_without_a_lead_in_has_nothing_to_repeat(
    load_md: Callable[[str], Document],
) -> None:
    doc = load_md(f"## A\n\n{list_md(6)}\n")
    chunks = chunker(max_tokens=20).split(doc)
    assert [c.metadata["tokens"] for c in chunks] == [20, 10]
    assert chunks[1].text.startswith("- item5")
    assert not any(c.metadata.get("repeated_prefix") for c in chunks)


def test_nested_list_lines_stay_with_their_item(load_md: Callable[[str], Document]) -> None:
    items = "\n".join(f"- top{k} a b\n  - nested{k} c d" for k in range(1, 5))  # 8 tokens each
    doc = load_md(f"## A\n\n{items}\n")
    chunks = chunker(max_tokens=20).split(doc)
    assert len(chunks) == 2
    for c in chunks:
        lines = c.text.split("\n")
        assert all(line.startswith("- top") for line in lines[0::2])
        assert all(line.startswith("  - nested") for line in lines[1::2])


# --- tables -----------------------------------------------------------------------------------


def test_oversize_table_splits_by_rows_and_every_part_starts_with_the_header(
    load_md: Callable[[str], Document],
) -> None:
    rows = "\n".join(f"| r{k} | v{k} |" for k in range(1, 10))  # 5 tokens per row
    doc = load_md(f"## A\n\n| Item | Qty |\n| --- | --- |\n{rows}\n")
    chunks = chunker(max_tokens=30).split(doc)
    assert len(chunks) == 3
    for c in chunks:
        assert c.text.startswith("| Item | Qty |\n| --- | --- |\n")
        assert c.metadata["tokens"] <= 30
    assert [c.metadata.get("repeated_prefix", False) for c in chunks] == [False, True, True]
    body_rows = [line for c in chunks for line in c.text.split("\n")[2:]]
    assert body_rows == [f"| r{k} | v{k} |" for k in range(1, 10)]  # each row exactly once


def test_table_that_fits_is_kept_whole(load_md: Callable[[str], Document]) -> None:
    rows = "\n".join(f"| r{k} | v{k} |" for k in range(1, 4))
    doc = load_md(f"## A\n\n| Item | Qty |\n| --- | --- |\n{rows}\n")
    (chunk,) = chunker(max_tokens=100).split(doc)
    assert chunk.text.count("\n") == 4


# --- code -------------------------------------------------------------------------------------


def test_oversize_code_splits_at_blank_lines_never_mid_line(
    load_md: Callable[[str], Document],
) -> None:
    code = (
        "```py\na1 a2 a3 a4 a5\na6 a7 a8 a9 a10\n\n"
        "b1 b2 b3 b4 b5\nb6 b7 b8 b9 b10\n\n"
        "c1 c2 c3 c4 c5\n```"
    )
    doc = load_md(f"## A\n\n{code}\n")
    chunks = chunker(max_tokens=15).split(doc)
    assert len(chunks) == 3
    original_lines = set(code.split("\n"))
    for c in chunks:
        assert c.metadata["tokens"] <= 15
        assert set(c.text.split("\n")) - {""} <= original_lines
    assert chunks[0].text.startswith("```py")
    assert chunks[1].text.startswith("b1 b2")
    assert chunks[2].text.endswith("```")


def test_a_code_segment_over_the_limit_splits_between_lines(
    load_md: Callable[[str], Document],
) -> None:
    lines = [f"l{k}a l{k}b l{k}c l{k}d l{k}e" for k in range(1, 5)]  # 5 tokens per line
    doc = load_md("## A\n\n```\n" + "\n".join(lines) + "\n```\n")
    chunks = chunker(max_tokens=12).split(doc)
    assert all(c.metadata["tokens"] <= 12 for c in chunks)
    for c in chunks:
        assert set(c.text.split("\n")) <= {*lines, "```"}


def test_a_single_code_line_over_the_limit_is_hard_split(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = load_md(f"## A\n\n```\n{gen.words(30)}\n```\n")
    chunks = chunker(max_tokens=12).split(doc)
    assert all(c.metadata["tokens"] <= 12 for c in chunks)
    assert any(c.metadata.get("hard_split") for c in chunks)
