"""Tests for the BM25 keyword index: formula, parameters, statistics and the bm25s oracle.

The oracle (bm25s, ``method="lucene"``) is a development-only dependency used here and nowhere
else. It uses the same IDF, ``ln(1 + (N - n + 0.5) / (n + 0.5))``, but drops the ``(k1 + 1)``
factor in the term-frequency part, so its scores are ours divided by ``k1 + 1`` (rankings are
identical). Both sides are fed the same tokens.
"""

from __future__ import annotations

import math
import random

import bm25s
import numpy as np
import pytest

from ragkit.models import Chunk
from ragkit.stores.keyword.analysis import analyze
from ragkit.stores.keyword.bm25 import Bm25Index

INDEX = "docs@v1"


def chunk(chunk_id: str, text: str, doc_id: str | None = None) -> Chunk:
    return Chunk(chunk_id, doc_id or chunk_id, text, text, 0, len(text), (), {})


async def scores(index: Bm25Index, query: str) -> dict[str, float]:
    return {r.chunk.chunk_id: r.score for r in await index.search(INDEX, query, 1000)}


# --- the analyzer -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("Sick Leave", ["sick", "leave"]),
        ("medical-certificate, within 3 days.", ["medical", "certificate", "within", "3", "days"]),
        ("snake_case and CamelCase", ["snake_case", "and", "camelcase"]),
        ("price: $12.50 (EUR)", ["price", "12", "50", "eur"]),
        ("Straße CAFÉ", ["strasse", "café"]),  # case-folded: ss
        ("café", ["café"]),  # a decomposed accent is the same word as the composed one
        ("", []),
        ("  ... --- ", []),
    ],
)
def test_the_analyzer_lowercases_and_splits_on_non_word_characters(
    text: str, tokens: list[str]
) -> None:
    assert analyze(text) == tokens


def test_the_analyzer_does_no_stemming_and_no_stop_word_removal() -> None:
    assert analyze("the running dogs") == ["the", "running", "dogs"]


# --- the formula, by hand -------------------------------------------------------------------------

# d1: the cat sat on the mat (6 tokens)   d2: the dog sat (3)   d3: cat dog bird (3)
# N = 3, average length 4, k1 = 0.9, b = 0.4, "cat" and "the" and "sat" each occur in 2 documents:
# idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6).
HAND_DOCS = [
    chunk("d1", "the cat sat on the mat"),
    chunk("d2", "the dog sat"),
    chunk("d3", "cat dog bird"),
]


async def hand_index() -> Bm25Index:
    index = Bm25Index()
    await index.upsert(INDEX, HAND_DOCS)
    return index


async def test_scores_match_the_hand_computed_values_for_one_term() -> None:
    index = await hand_index()
    idf = math.log(1.6)
    # length normalisation: k1 * (1 - b + b * dl / avgdl) = 0.9 * (0.6 + 0.4 * dl / 4)
    d1 = idf * 1 * 1.9 / (1 + 0.9 * (0.6 + 0.4 * 6 / 4))  # = ln(1.6) * 1.9 / 2.08
    d3 = idf * 1 * 1.9 / (1 + 0.9 * (0.6 + 0.4 * 3 / 4))  # = ln(1.6) * 1.9 / 1.81
    got = await scores(index, "cat")
    assert set(got) == {"d1", "d3"}
    assert got["d1"] == pytest.approx(math.log(1.6) * 1.9 / 2.08, abs=1e-12)
    assert got["d1"] == pytest.approx(d1, abs=1e-12)
    assert got["d3"] == pytest.approx(math.log(1.6) * 1.9 / 1.81, abs=1e-12)
    assert got["d3"] == pytest.approx(d3, abs=1e-12)
    assert got["d1"] == pytest.approx(0.4293302, abs=1e-6)
    assert got["d3"] == pytest.approx(0.4933740, abs=1e-6)


async def test_scores_match_the_hand_computed_values_for_two_terms_and_repeated_terms() -> None:
    index = await hand_index()
    idf = math.log(1.6)
    got = await scores(index, "the sat")
    # d1: "the" twice (tf 2) and "sat" once, dl 6; d2: each once, dl 3.
    assert got["d1"] == pytest.approx(
        idf * (2 * 1.9 / (2 + 1.08) + 1 * 1.9 / (1 + 1.08)), abs=1e-12
    )
    assert got["d2"] == pytest.approx(idf * 2 * (1.9 / (1 + 0.81)), abs=1e-12)
    assert got["d1"] == pytest.approx(1.0092049, abs=1e-6)
    assert got["d2"] == pytest.approx(0.9867479, abs=1e-6)
    assert "d3" not in got

    twice = await scores(index, "cat cat")  # a repeated query term counts twice
    once = await scores(index, "cat")
    assert twice["d1"] == pytest.approx(2 * once["d1"], abs=1e-12)


async def test_the_idf_is_the_lucene_form_and_never_negative() -> None:
    index = Bm25Index(k1=0.0, b=0.0)  # with k1 = 0 each matching term contributes just its idf
    docs = [chunk(f"c{i}", "common " + ("rare" if i == 0 else "other")) for i in range(10)]
    await index.upsert(INDEX, docs)
    n_docs = 10
    common = (await scores(index, "common"))["c0"]
    assert common == pytest.approx(math.log(1 + (n_docs - 10 + 0.5) / (10 + 0.5)), abs=1e-12)
    assert common > 0  # a term in every document still scores (plain Robertson IDF would not)
    rare = (await scores(index, "rare"))["c0"]
    assert rare == pytest.approx(math.log(1 + (n_docs - 1 + 0.5) / (1 + 0.5)), abs=1e-12)


async def test_b_controls_length_normalisation_and_k1_term_frequency_saturation() -> None:
    docs = [chunk("short", "word " + "x " * 2), chunk("long", "word " + "y " * 50)]
    no_norm = Bm25Index(b=0.0)
    full_norm = Bm25Index(b=1.0)
    await no_norm.upsert(INDEX, docs)
    await full_norm.upsert(INDEX, docs)
    flat = await scores(no_norm, "word")
    assert flat["short"] == pytest.approx(flat["long"], abs=1e-12)  # lengths ignored
    norm = await scores(full_norm, "word")
    assert norm["short"] > norm["long"]

    saturating = Bm25Index(k1=0.5, b=0.0)
    linear = Bm25Index(k1=100.0, b=0.0)
    texts = [chunk("one", "term filler"), chunk("many", "term term term term filler")]
    await saturating.upsert(INDEX, texts)
    await linear.upsert(INDEX, texts)
    s = await scores(saturating, "term")
    li = await scores(linear, "term")
    assert s["many"] / s["one"] < li["many"] / li["one"]
    assert li["many"] / li["one"] == pytest.approx(4, rel=0.1)  # nearly linear in tf


def test_the_defaults_are_the_beir_comparable_ones() -> None:
    index = Bm25Index()
    assert (index.k1, index.b) == (0.9, 0.4)


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="k1"):
        Bm25Index(k1=-0.1)
    with pytest.raises(ValueError, match=r"\bb\b"):
        Bm25Index(b=1.5)
    with pytest.raises(ValueError, match=r"\bb\b"):
        Bm25Index(b=-0.1)


# --- statistics after deletes and replacements ----------------------------------------------------


async def test_delete_removes_the_document_from_postings_and_statistics() -> None:
    index = await hand_index()
    assert index.stats(INDEX) == {"documents": 3, "average_length": 4.0, "terms": 7}
    await index.delete_doc(INDEX, "d1")  # the only document with "on" and "mat"
    stats = index.stats(INDEX)
    assert stats == {"documents": 2, "average_length": 3.0, "terms": 5}
    assert await scores(index, "mat") == {}
    # N = 2 and average length 3 now: "cat" occurs in d3 only.
    expected = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5)) * 1.9 / (1 + 0.9 * (0.6 + 0.4 * 3 / 3))
    assert (await scores(index, "cat"))["d3"] == pytest.approx(expected, abs=1e-12)


async def test_replacing_a_chunk_updates_the_statistics() -> None:
    index = await hand_index()
    await index.upsert(
        INDEX, [chunk("d2", "a much longer replacement text for the second document")]
    )
    assert index.stats(INDEX)["documents"] == 3
    assert index.stats(INDEX)["average_length"] == pytest.approx((6 + 9 + 3) / 3)
    assert "d2" not in await scores(index, "dog")


async def test_an_emptied_index_has_empty_statistics() -> None:
    index = await hand_index()
    for doc in ("d1", "d2", "d3"):
        await index.delete_doc(INDEX, doc)
    assert index.stats(INDEX) == {"documents": 0, "average_length": 0.0, "terms": 0}
    assert await index.search(INDEX, "cat", 5) == []
    assert index.stats("never-built@v1") == {"documents": 0, "average_length": 0.0, "terms": 0}


async def test_chunks_with_no_indexable_text_are_stored_but_never_match() -> None:
    index = Bm25Index()
    await index.upsert(INDEX, [chunk("blank", "... --- ..."), chunk("real", "alpha beta")])
    assert index.stats(INDEX)["documents"] == 2
    assert list(await scores(index, "alpha")) == ["real"]


# --- the oracle: bm25s, method="lucene" -----------------------------------------------------------

VOCAB = [f"w{i}" for i in range(60)]


def random_corpus(rng: random.Random, n: int) -> list[str]:
    weights = [1 / (rank + 1) for rank in range(len(VOCAB))]  # a few common words, many rare ones
    return [" ".join(rng.choices(VOCAB, weights=weights, k=rng.randint(3, 40))) for _ in range(n)]


def random_queries(rng: random.Random, n: int) -> list[str]:
    queries = []
    for _ in range(n):
        words = rng.choices(VOCAB, k=rng.randint(1, 5))
        if rng.random() < 0.3:
            words.append("neverindexed")  # an unknown term must simply be ignored
        if rng.random() < 0.3:
            words.append(words[0])  # a repeated term counts twice
        queries.append(" ".join(words))
    return queries


def oracle_for(texts: list[str], k1: float, b: float) -> bm25s.BM25:
    oracle = bm25s.BM25(k1=k1, b=b, method="lucene", dtype="float64")
    oracle.index([analyze(t) for t in texts], show_progress=False)
    return oracle


def oracle_scores(oracle: bm25s.BM25, query: str) -> np.ndarray | None:
    tokens = analyze(query)
    if not tokens:
        return None
    return np.asarray(oracle.get_scores(tokens), dtype=np.float64)


def assert_same_scores_and_ranking(
    ours: dict[str, float], ids: list[str], expected: np.ndarray, k1: float
) -> None:
    position = {chunk_id: n for n, chunk_id in enumerate(ids)}
    got = np.array([ours.get(chunk_id, 0.0) for chunk_id in ids])
    # Scores agree up to the dropped (k1 + 1) factor.
    assert np.allclose(got, expected * (k1 + 1), rtol=1e-9, atol=1e-12)
    # The same documents match, in the same order. Documents whose scores are equal (to float
    # precision) may swap, because the two libraries sum a document's terms in a different order.
    ours_order = [position[chunk_id] for chunk_id in ours]  # search results are in rank order
    theirs_order = [
        n for n in sorted(range(len(expected)), key=lambda n: (-expected[n], n)) if expected[n] > 0
    ]
    assert len(ours_order) == len(theirs_order)
    for a, b in zip(ours_order, theirs_order, strict=True):
        assert a == b or abs(expected[a] - expected[b]) <= 1e-9 * max(expected[a], expected[b])


@pytest.mark.parametrize(("k1", "b"), [(0.9, 0.4), (1.2, 0.75), (1.5, 0.3), (0.5, 1.0)])
async def test_ranking_and_scores_match_bm25s_on_200_random_documents(k1: float, b: float) -> None:
    rng = random.Random(1234)
    texts = random_corpus(rng, 200)
    ids = [f"c{i}" for i in range(200)]
    index = Bm25Index(k1=k1, b=b)
    await index.upsert(INDEX, [chunk(i, t) for i, t in zip(ids, texts, strict=True)])
    oracle = oracle_for(texts, k1, b)

    checked = 0
    for query in random_queries(rng, 200):
        expected = oracle_scores(oracle, query)
        if expected is None:
            continue
        ours = await scores(index, query)
        assert_same_scores_and_ranking(ours, ids, expected, k1)
        checked += 1
    assert checked >= 190


async def test_ranking_still_matches_after_deletes_and_replacements() -> None:
    rng = random.Random(99)
    texts = random_corpus(rng, 120)
    ids = [f"c{i}" for i in range(120)]
    index = Bm25Index()
    await index.upsert(
        INDEX,
        [chunk(i, t, doc_id=f"d{n // 4}") for n, (i, t) in enumerate(zip(ids, texts, strict=True))],
    )
    for doc in ("d3", "d10", "d17"):
        await index.delete_doc(INDEX, doc)
    kept = [n for n in range(120) if f"d{n // 4}" not in ("d3", "d10", "d17")]
    replacement = random_corpus(rng, 1)[0]
    await index.upsert(INDEX, [chunk(ids[kept[5]], replacement, doc_id="dX")])

    final_ids = [ids[n] for n in kept]
    final_texts = [texts[n] for n in kept]
    final_texts[5] = replacement
    # A replaced chunk moves to the end of the insertion order, so compare in that order.
    moved_id, moved_text = final_ids.pop(5), final_texts.pop(5)
    final_ids.append(moved_id)
    final_texts.append(moved_text)

    oracle = oracle_for(final_texts, 0.9, 0.4)
    for query in random_queries(rng, 60):
        expected = oracle_scores(oracle, query)
        if expected is None:
            continue
        assert_same_scores_and_ranking(await scores(index, query), final_ids, expected, 0.9)
