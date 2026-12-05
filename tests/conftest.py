"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import settings

from ragkit.models import Document

# A failing property test prints a blob that replays exactly that input (@reproduce_failure),
# so an intermittent failure is not lost with the terminal output of one run.
settings.register_profile("ragkit", print_blob=True)
settings.load_profile("ragkit")

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(autouse=True)
def _no_dot_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command line reads ``.env``; a test must never pick up the real one."""
    monkeypatch.setenv("RAGKIT_ENV_FILE", "")


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def docs_dir() -> Path:
    return FIXTURES / "docs"


def _assert_valid_document(doc: Document) -> None:
    """Structural invariants every loader must satisfy (design 8.2, rule 4: exact spans)."""
    assert doc.doc_id
    assert doc.content_hash
    text = doc.text
    previous_end = 0
    for section in doc.sections:
        assert 0 <= section.start <= section.end <= len(text), section
        assert section.start >= previous_end, "sections overlap or are out of order"
        if section.heading_start >= 0:
            assert previous_end <= section.heading_start <= section.start
            assert section.start == section.heading_start or (
                text[section.heading_start : section.start].strip() != ""
            ), "heading line is empty"
        previous_end = section.end
        cursor = section.start
        leftover: list[str] = []
        for block in section.blocks:
            assert section.start <= block.start < block.end <= section.end, (section, block)
            assert block.start >= cursor, "blocks overlap or are out of order"
            slice_ = text[block.start : block.end]
            assert slice_ == slice_.strip(), f"block span has stray whitespace: {slice_!r}"
            leftover.append(text[cursor : block.start])
            cursor = block.end
        leftover.append(text[cursor : section.end])
        assert "".join(leftover).strip() == "", "section text not covered by its blocks"
        if section.blocks:
            assert section.start == section.blocks[0].start
            assert section.end == section.blocks[-1].end


@pytest.fixture
def assert_valid_document() -> Callable[[Document], None]:
    return _assert_valid_document


@pytest.fixture
def load_md(tmp_path: Path) -> Callable[[str], Document]:
    """Parse Markdown text with the real loader (so spans and sections are exactly as in use)."""
    from ragkit.ingest.loaders.markdown import MarkdownLoader

    counter = iter(range(1_000_000))

    def _load(text: str) -> Document:
        path = tmp_path / f"doc{next(counter)}.md"
        path.write_text(text, encoding="utf-8", newline="")
        (doc,) = list(MarkdownLoader().load(str(path)))
        return doc

    return _load


class TextGen:
    """Builds text whose size in ``words`` tokens is known exactly."""

    @staticmethod
    def sentence(tag: str, n: int = 10) -> str:
        """``n`` word-tokens: the tag (capitalised), n-2 filler words and a final 'end.'"""
        assert tag[:1].isupper() and n >= 3
        return f"{tag} " + " ".join(["x"] * (n - 2)) + " end."

    @classmethod
    def para(cls, tag: str, sentences: int, n: int = 10) -> str:
        """``sentences`` sentences of ``n`` tokens each, tagged ``{tag}s1``, ``{tag}s2``, ..."""
        return " ".join(cls.sentence(f"{tag}s{k}", n) for k in range(1, sentences + 1))

    @staticmethod
    def words(count: int, tag: str = "w") -> str:
        """``count`` distinct words with no punctuation (one long unpunctuated 'sentence')."""
        return " ".join(f"{tag}{i}" for i in range(1, count + 1))


@pytest.fixture
def gen() -> type[TextGen]:
    return TextGen
