"""Tests for text normalisation (NFC, whitespace) done before hashing."""

from __future__ import annotations

import unicodedata

from hypothesis import given
from hypothesis import strategies as st

from ragkit.ingest.normalize import normalize_text


def test_line_endings_become_lf() -> None:
    assert normalize_text("a\r\nb\rc\n") == "a\nb\nc"


def test_unicode_is_nfc() -> None:
    decomposed = unicodedata.normalize("NFD", "caf\u00e9")
    assert decomposed != "caf\u00e9"
    assert normalize_text(decomposed) == "caf\u00e9"


def test_unusual_spaces_become_plain_spaces() -> None:
    assert normalize_text("a\u00a0b\u2009c\u202fd\u3000e") == "a b c d e"


def test_trailing_whitespace_is_stripped_per_line() -> None:
    assert normalize_text("a  \t\nb \n") == "a\nb"


def test_runs_of_blank_lines_collapse_to_one_blank_line() -> None:
    assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"


def test_leading_and_trailing_blank_lines_are_removed() -> None:
    assert normalize_text("\n\n  \nhello\n\n\n") == "hello"


def test_interior_spaces_and_indentation_are_kept() -> None:
    assert normalize_text("def f():\n    return  1") == "def f():\n    return  1"


def test_bom_is_removed() -> None:
    assert normalize_text("\ufeffhello") == "hello"


@given(st.text())
def test_normalisation_is_idempotent(text: str) -> None:
    once = normalize_text(text)
    assert normalize_text(once) == once
