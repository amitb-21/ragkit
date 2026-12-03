"""Property tests: the chunkers' guarantees hold for random documents (design 8.2, 22)."""

from __future__ import annotations

import itertools
from collections.abc import Callable

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ragkit.ingest.chunkers.fixed import FixedWindowChunker
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.ingest.loaders.plaintext import plaintext_document
from ragkit.models import Chunk, Document
from ragkit.tokenize import WordTokenizer

WORDS = WordTokenizer()
KEEP_MAX = 150

word = st.sampled_from(["alpha", "beta", "gamma", "delta", "x", "y", "zeta"])


@st.composite
def sentence(draw: st.DrawFn) -> str:
    body = draw(st.lists(word, min_size=1, max_size=12))
    return draw(st.sampled_from(["Start", "Next", "7th", "Then"])) + " " + " ".join(body) + "."


@st.composite
def paragraph(draw: st.DrawFn) -> str:
    sentences = draw(st.lists(sentence(), min_size=1, max_size=14))
    if draw(st.booleans()):
        sentences[0] = "Clause 4 " + sentences[0]  # starts a keep-together unit when enabled
    return " ".join(sentences)


@st.composite
def list_block(draw: st.DrawFn) -> str:
    items = draw(st.lists(st.lists(word, min_size=1, max_size=8), min_size=1, max_size=10))
    return "\n".join("- " + " ".join(item) for item in items)


@st.composite
def table_block(draw: st.DrawFn) -> str:
    rows = draw(st.integers(min_value=1, max_value=12))
    lines = ["| name | value |", "| --- | --- |"]
    lines += [f"| {draw(word)} | {draw(word)} |" for _ in range(rows)]
    return "\n".join(lines)


@st.composite
def code_block(draw: st.DrawFn) -> str:
    lines = draw(
        st.lists(
            st.one_of(st.just(""), st.lists(word, min_size=1, max_size=10).map(" ".join)),
            min_size=1,
            max_size=10,
        )
    )
    return "\n".join(["```", *lines, "```"])


def no_adjacent_lists(blocks: list[str]) -> bool:
    return all(
        not (a.startswith("- ") and b.startswith("- ")) for a, b in itertools.pairwise(blocks)
    )


block = st.one_of(paragraph(), paragraph(), list_block(), table_block(), code_block())
section = st.tuples(
    st.sampled_from([2, 3]),
    st.lists(word, min_size=1, max_size=2).map(" ".join),
    st.lists(block, min_size=1, max_size=6).filter(no_adjacent_lists),
)


def render(title: str, sections: list[tuple[int, str, list[str]]]) -> str:
    parts = [f"# {title}"]
    for level, heading, blocks in sections:
        parts.append("#" * level + " " + heading)
        parts.extend(blocks)
    return "\n\n".join(parts) + "\n"


settings_ = settings(
    max_examples=250, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def words(text: str) -> int:
    return WORDS.count(text)


@settings_
@given(
    title=word,
    sections=st.lists(section, min_size=1, max_size=6),
    max_tokens=st.integers(min_value=60, max_value=140),
    min_ratio=st.sampled_from([0.0, 0.3, 0.7]),
    overlap_tokens=st.sampled_from([0, 8, 30, 59]),
    overlap=st.sampled_from(["none", "last_block"]),
    keep=st.booleans(),
    merge_small=st.sampled_from(["siblings", "any"]),
)
def test_structure_aware_guarantees(
    load_md: Callable[[str], Document],
    title: str,
    sections: list[tuple[int, str, list[str]]],
    max_tokens: int,
    min_ratio: float,
    overlap_tokens: int,
    overlap: str,
    keep: bool,
    merge_small: str,
) -> None:
    doc = load_md(render(title, sections))
    min_tokens = int(max_tokens * min_ratio)

    def make() -> StructureAwareChunker:
        return StructureAwareChunker(
            tokenizer="words",
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            overlap=overlap,
            merge_small=merge_small,
            overlap_tokens=overlap_tokens,
            keep_together=[r"Clause \d+"] if keep else [],
            keep_together_max_tokens=KEEP_MAX,
        )

    chunks = make().split(doc)

    # Stable ids; no duplicates; in document order; never empty.
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in make().split(doc)]
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert [c.start for c in chunks] == sorted(c.start for c in chunks)
    for c in chunks:
        assert c.text.strip()
        assert c.metadata["tokens"] == words(c.text)
        assert c.metadata["overlap_tokens"] <= overlap_tokens
        if not c.metadata.get("repeated_prefix"):
            assert c.text == doc.text[c.start : c.end]

    # Size limit: only a kept unit may exceed max_tokens, and then only up to the cap.
    for c in chunks:
        if c.metadata.get("oversize_unit"):
            assert max_tokens < c.metadata["tokens"] <= KEEP_MAX
        else:
            assert c.metadata["tokens"] <= max_tokens, c.text

    section_tokens = [sum(words(doc.text[b.start : b.end]) for b in s.blocks) for s in doc.sections]

    def hit(chunk: Chunk) -> list[int]:
        return [
            index
            for index, sec in enumerate(doc.sections)
            if chunk.start < sec.end and chunk.end > sec.start
        ]

    # No chunk crosses a section unless small sections were merged under one parent.
    for c in chunks:
        indexes = hit(c)
        if len(indexes) > 1:
            assert indexes == list(range(indexes[0], indexes[-1] + 1))
            parents = {doc.sections[i].heading_path[:-1] for i in indexes}
            assert len(parents) == 1 and all(doc.sections[i].heading_path for i in indexes)
            if merge_small == "siblings":
                assert all(section_tokens[i] < min_tokens for i in indexes)
            else:
                assert any(section_tokens[i] < min_tokens for i in indexes)
            assert c.heading_path == doc.sections[indexes[0]].heading_path[:-1]

    # A block that fits is never split: some chunk contains it whole.
    for s in doc.sections:
        for b in s.blocks:
            if words(doc.text[b.start : b.end]) <= max_tokens:
                assert any(c.start <= b.start and b.end <= c.end for c in chunks), doc.text[
                    b.start : b.end
                ]

    # Coverage: every non-whitespace character of every section is inside some chunk span.
    covered = [False] * len(doc.text)
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = True
    for s in doc.sections:
        for i in range(s.start, s.end):
            assert covered[i] or doc.text[i].isspace(), (i, doc.text[i - 20 : i + 20])


@settings_
@given(
    n_words=st.integers(min_value=0, max_value=600),
    max_tokens=st.integers(min_value=5, max_value=120),
    overlap_ratio=st.sampled_from([0.0, 0.2, 0.5]),
)
def test_fixed_guarantees(n_words: int, max_tokens: int, overlap_ratio: float) -> None:
    text = " ".join(f"w{i}" for i in range(n_words))
    doc = plaintext_document("d", text, title="T")
    overlap_tokens = int(max_tokens * overlap_ratio)
    chunker = FixedWindowChunker(
        tokenizer="words", max_tokens=max_tokens, overlap_tokens=overlap_tokens
    )
    chunks = chunker.split(doc)
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in chunker.split(doc)]
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    if n_words == 0:
        assert chunks == []
        return
    assert chunks[0].start == 0 and chunks[-1].end == len(doc.text)
    for c in chunks:
        assert 0 < c.metadata["tokens"] <= max_tokens
        assert c.text == doc.text[c.start : c.end]
        assert c.metadata["tokens"] == words(c.text)
    for left, right in itertools.pairwise(chunks):
        # Windows overlap, or are separated by whitespace only: no text is skipped.
        assert right.start < left.end or doc.text[left.end : right.start].strip() == ""
        assert right.start > left.start
