"""Text analysis for the keyword index: how text becomes the terms BM25 counts.

``plain``: case-folded Unicode words (letters, digits and underscores), nothing else.
``english``: the same words without Lucene's English stop words, then Porter-stemmed, close to
Lucene's ``EnglishAnalyzer`` (which also strips possessive ``'s`` first, and whose Porter code has
two small departures from the 1980 algorithm used here).

The same function is used for chunks and for queries.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Callable
from functools import lru_cache

import snowballstemmer

_WORD = re.compile(r"\w+")

# EnglishAnalyzer.ENGLISH_STOP_WORDS_SET
ENGLISH_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "if",
        "in",
        "into",
        "is",
        "it",
        "no",
        "not",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "will",
        "with",
    }
)

_PORTER = snowballstemmer.stemmer("porter")
_PORTER_LOCK = threading.Lock()  # a stemmer object holds the word it is working on


@lru_cache(maxsize=200_000)  # a corpus repeats its vocabulary, and the stemmer is pure Python
def _stem(word: str) -> str:
    with _PORTER_LOCK:
        return str(_PORTER.stemWord(word))


def analyze(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold())


def analyze_english(text: str) -> list[str]:
    return [_stem(word) for word in analyze(text) if word not in ENGLISH_STOP_WORDS]


Analyzer = Callable[[str], list[str]]
ANALYZERS: dict[str, Analyzer] = {"plain": analyze, "english": analyze_english}
