"""Property test: Markdown rendered from known blocks parses back to exactly those blocks."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ragkit.ingest.loaders.markdown import MarkdownLoader
from ragkit.models import Document

word = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8)
words = st.lists(word, min_size=1, max_size=10).map(" ".join)

paragraph = words.map(lambda text: ("paragraph", text))
bullet_list = st.lists(words, min_size=1, max_size=4).map(
    lambda items: ("list", "\n".join(f"- {item}" for item in items))
)


@st.composite
def table_block(draw: st.DrawFn) -> tuple[str, str]:
    columns = draw(st.integers(min_value=1, max_value=4))
    n_rows = draw(st.integers(min_value=1, max_value=3))

    def row() -> str:
        return "| " + " | ".join(draw(st.lists(word, min_size=columns, max_size=columns))) + " |"

    separator = "| " + " | ".join(["---"] * columns) + " |"
    return ("table", "\n".join([row(), separator, *(row() for _ in range(n_rows))]))


code_line = st.one_of(
    st.just(""),
    words,
    words.map(lambda text: f"# {text}"),
    words.map(lambda text: f"- {text}"),
    words.map(lambda text: f"| {text} |"),
)


@st.composite
def code_block(draw: st.DrawFn) -> tuple[str, str]:
    lines = draw(st.lists(code_line, min_size=1, max_size=6))
    return ("code", "\n".join(["```", *lines, "```"]))


block = st.one_of(paragraph, bullet_list, table_block(), code_block())


def no_adjacent_lists(blocks: list[tuple[str, str]]) -> bool:
    # Two lists separated only by a blank line are one list in Markdown, so don't generate them.
    return all(not (a[0] == "list" and b[0] == "list") for a, b in itertools.pairwise(blocks))


section = st.tuples(words, st.lists(block, min_size=1, max_size=5).filter(no_adjacent_lists))


# assert_valid_document is stateless, so sharing the fixture across examples is safe.
# No deadline: each example writes and reads a file, so its time mostly reflects the machine's load
# (a 362 ms outlier against the usual few ms made this test fail now and then).
@settings(
    max_examples=250, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(title=words, sections=st.lists(section, min_size=1, max_size=4))
def test_rendered_markdown_parses_back_to_the_same_blocks(
    tmp_path_factory: pytest.TempPathFactory,
    assert_valid_document: Callable[[Document], None],
    title: str,
    sections: list[tuple[str, list[tuple[str, str]]]],
) -> None:
    parts = [f"# {title}"]
    for heading, blocks in sections:
        parts.append(f"## {heading}")
        parts.extend(text for _, text in blocks)
    source = "\n\n".join(parts) + "\n"

    path = tmp_path_factory.mktemp("md") / "doc.md"
    path.write_text(source, encoding="utf-8", newline="")
    (doc,) = list(MarkdownLoader().load(str(path)))

    assert_valid_document(doc)
    assert doc.title == title
    assert [s.heading_path for s in doc.sections] == [(heading,) for heading, _ in sections]
    for parsed, (_, expected_blocks) in zip(doc.sections, sections, strict=True):
        got = [(b.kind, doc.text[b.start : b.end]) for b in parsed.blocks]
        assert got == expected_blocks
