"""Tests for the token counters (no network: real models are marked slow)."""

from __future__ import annotations

from pathlib import Path

import pytest

import ragkit.tokenize as tokenize_module
from ragkit import registry
from ragkit.ports import Tokenizer
from ragkit.tokenize import HFTokenizer, WordTokenizer, create_tokenizer

TINY = Path(__file__).resolve().parents[1] / "fixtures" / "tokenizers" / "tiny-wordpiece.json"


def test_words_offsets_slice_back_to_the_words() -> None:
    text = "  Hello,  big\nworld "
    offsets = WordTokenizer().offsets(text)
    assert [text[a:b] for a, b in offsets] == ["Hello,", "big", "world"]
    assert WordTokenizer().count(text) == 3


def test_words_empty_text_has_no_tokens() -> None:
    assert WordTokenizer().offsets("  \n ") == []
    assert WordTokenizer().count("") == 0


def test_words_is_registered_and_satisfies_the_port() -> None:
    made = registry.create("tokenizer", {"type": "words"})
    assert isinstance(made, WordTokenizer)
    assert isinstance(made, Tokenizer)
    assert made.name == "words"


def test_create_tokenizer_resolves_names_and_passes_instances_through() -> None:
    assert isinstance(create_tokenizer("words"), WordTokenizer)
    instance = WordTokenizer()
    assert create_tokenizer(instance) is instance


def test_hf_tokenizer_from_a_local_file_counts_wordpieces() -> None:
    tok = HFTokenizer(str(TINY))
    assert isinstance(tok, Tokenizer)
    assert tok.count("hello world") == 2
    assert tok.count("unbelievable") == 3
    assert tok.count("Hello, world.") == 4
    assert tok.count("xyz") == 1  # unknown word is one [UNK]
    assert tok.count("") == 0


def test_hf_offsets_slice_back_into_the_text_including_non_ascii() -> None:
    tok = HFTokenizer(str(TINY))
    text = "un" + "believable héllo world"
    pieces = [text[a:b] for a, b in tok.offsets(text)]
    assert pieces == ["un", "believ", "able", "héllo", "world"]


def test_hf_special_tokens_are_not_counted() -> None:
    # The fixture's template adds [CLS] and [SEP]; counting must ignore them.
    assert HFTokenizer(str(TINY)).count("hello") == 1


def test_hf_truncation_is_disabled() -> None:
    # The fixture file enables truncation at 16 tokens; long chunks must still be counted fully.
    assert HFTokenizer(str(TINY)).count("hello " * 100) == 100


def test_hf_tokenizer_name_identifies_the_source() -> None:
    assert HFTokenizer(str(TINY)).name == str(TINY)


def test_unloadable_tokenizer_error_suggests_the_offline_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(source: str) -> object:
        raise OSError("no network")

    monkeypatch.setattr(tokenize_module, "_load_fast", fail)
    with pytest.raises(ValueError, match=r"some/model.*words"):
        HFTokenizer("some/model")


@pytest.mark.slow
def test_real_bge_tokenizer_counts_without_truncating() -> None:
    tok = create_tokenizer("BAAI/bge-small-en-v1.5")
    assert tok.count("sick leave needs a medical certificate") >= 6
    assert tok.count("word " * 1000) >= 1000
