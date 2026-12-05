"""The keyword analyzers: ``plain`` words, and ``english`` (Lucene stop words plus Porter)."""

from __future__ import annotations

import pytest

from ragkit.config import AppConfig, ConfigError, load_config
from ragkit.models import Chunk
from ragkit.stores.factory import build_keyword_index
from ragkit.stores.keyword.analysis import (
    ANALYZERS,
    ENGLISH_STOP_WORDS,
    analyze,
    analyze_english,
)
from ragkit.stores.keyword.bm25 import Bm25Index

# EnglishAnalyzer.ENGLISH_STOP_WORDS_SET in Lucene
LUCENE = (
    "a an and are as at be but by for if in into is it no not of on or such that the their then "
    "there these they this to was will with"
)


def test_the_stop_words_are_lucenes_english_set() -> None:
    assert set(LUCENE.split()) == ENGLISH_STOP_WORDS
    assert len(ENGLISH_STOP_WORDS) == 33


@pytest.mark.parametrize(
    ("word", "stem"),
    [  # examples from Porter's 1980 paper
        ("caresses", "caress"),
        ("ponies", "poni"),
        ("cats", "cat"),
        ("feed", "feed"),
        ("agreed", "agre"),
        ("plastered", "plaster"),
        ("motoring", "motor"),
        ("hopping", "hop"),
        ("relational", "relat"),
        ("conditional", "condit"),
        ("generalizations", "gener"),
        ("oscillators", "oscil"),
    ],
)
def test_english_words_are_porter_stemmed(word: str, stem: str) -> None:
    assert analyze_english(word) == [stem]


def test_stop_words_are_removed_before_stemming() -> None:
    assert analyze_english("This was it, and these ARE the") == []  # "was" must not become "wa"
    assert analyze_english("The motoring of the Cats") == ["motor", "cat"]


def test_numbers_and_other_scripts_pass_through() -> None:
    assert analyze_english("COVID-19 in 2021 naïve") == ["covid", "19", "2021", "naïv"]


def test_plain_is_unchanged_and_both_are_listed() -> None:
    assert analyze("The Cats are running") == ["the", "cats", "are", "running"]
    assert {"plain": analyze, "english": analyze_english} == ANALYZERS


def chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(chunk_id, chunk_id, text, text, 0, len(text))


async def test_the_english_index_matches_other_forms_of_a_word() -> None:
    docs = [chunk("a", "the vaccinated patients"), chunk("b", "an unrelated report")]
    plain, english = Bm25Index(), Bm25Index(analyzer="english")
    for index in (plain, english):
        await index.upsert("i", docs)
    assert await plain.search("i", "vaccinating patient", 5) == []
    assert [r.chunk.chunk_id for r in await english.search("i", "vaccinating patient", 5)] == ["a"]
    assert await english.search("i", "the and of", 5) == []
    assert english.stats("i")["average_length"] == 2.0  # stop words do not count as length
    await english.delete_doc("i", "a")
    assert await english.search("i", "patients", 5) == []


def test_an_unknown_analyzer_is_refused() -> None:
    with pytest.raises(ValueError, match=r"analyzer.*english.*plain"):
        Bm25Index(analyzer="french")


async def test_the_analyzer_is_selected_in_config(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, found in (("english", 1), ("plain", 0)):
        index = build_keyword_index(AppConfig(keyword_index={"analyzer": name}))
        await index.upsert("i", [chunk("a", "cats")])
        assert len(await index.search("i", "cat", 5)) == found
    monkeypatch.setenv("RAG__KEYWORD_INDEX__ANALYZER", "english")
    assert load_config().keyword_index.analyzer == "english"
    monkeypatch.setenv("RAG__KEYWORD_INDEX__ANALYZER", "french")
    with pytest.raises(ConfigError, match=r"keyword_index\.analyzer"):
        load_config()


def test_english_is_the_default_chosen_on_dev() -> None:  # decision D70
    assert AppConfig().keyword_index.analyzer == "english"
