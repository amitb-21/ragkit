"""Tests for the embedder fingerprint and the index metadata store (refuse a different embedder)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.embed.fingerprint import describe, differences, from_json, to_json
from ragkit.models import EmbedderFingerprint
from ragkit.stores.index_meta import EmbedderMismatchError, IndexMetaStore

BGE = EmbedderFingerprint(
    "BAAI/bge-small-en-v1.5", 384, "Represent this sentence for searching relevant passages: ", ""
)
E5 = EmbedderFingerprint("intfloat/e5-small-v2", 384, "query: ", "passage: ")


def test_fingerprint_round_trips_through_json() -> None:
    assert from_json(to_json(BGE)) == BGE
    assert from_json(to_json(E5)) == E5
    odd = EmbedderFingerprint("m", 8, 'quo"te\n', "", False)
    assert from_json(to_json(odd)) == odd


def test_describe_and_differences_name_what_changed() -> None:
    assert "BAAI/bge-small-en-v1.5" in describe(BGE)
    assert "384" in describe(BGE)
    assert differences(BGE, BGE) == []
    diffs = differences(BGE, E5)
    assert any("model" in d for d in diffs)
    assert any("query prefix" in d for d in diffs)
    assert any("document prefix" in d for d in diffs)
    assert not any("dim" in d for d in diffs)
    assert any("dim" in d for d in differences(BGE, EmbedderFingerprint(BGE.model_id, 768, "", "")))
    assert any(
        "normalize" in d
        for d in differences(
            BGE, EmbedderFingerprint(BGE.model_id, 384, BGE.query_prefix, "", False)
        )
    )


def test_the_first_add_records_the_embedder_and_later_adds_must_match() -> None:
    store = IndexMetaStore()
    assert store.get("docs@v1") is None
    store.bind("docs@v1", BGE)
    assert store.get("docs@v1") == BGE
    store.bind("docs@v1", BGE)  # the same embedder again is fine (idempotent)


@pytest.mark.parametrize(
    "other",
    [
        E5,
        EmbedderFingerprint(BGE.model_id, 768, BGE.query_prefix, BGE.document_prefix),
        EmbedderFingerprint(BGE.model_id, 384, "different query prefix", BGE.document_prefix),
        EmbedderFingerprint(BGE.model_id, 384, BGE.query_prefix, "different document prefix"),
        EmbedderFingerprint(BGE.model_id, 384, BGE.query_prefix, BGE.document_prefix, False),
    ],
    ids=["model", "dim", "query-prefix", "document-prefix", "normalize"],
)
def test_adding_with_a_different_embedder_is_refused_with_a_reindex_message(
    other: EmbedderFingerprint,
) -> None:
    store = IndexMetaStore()
    store.bind("docs@v1", BGE)
    with pytest.raises(EmbedderMismatchError) as exc:
        store.bind("docs@v1", other)
    message = str(exc.value)
    assert "docs@v1" in message
    assert "re-index" in message.lower()
    assert BGE.model_id in message
    for diff in differences(BGE, other):
        assert diff in message
    assert store.get("docs@v1") == BGE  # the stored record is untouched


def test_querying_with_a_different_embedder_is_refused_too() -> None:
    store = IndexMetaStore()
    store.bind("docs@v1", BGE)
    store.check("docs@v1", BGE)
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        store.check("docs@v1", E5)


def test_querying_an_index_with_no_record_is_not_a_mismatch() -> None:
    IndexMetaStore().check("never-built@v1", BGE)


def test_a_mismatch_is_a_value_error_so_callers_can_catch_it_generally() -> None:
    assert issubclass(EmbedderMismatchError, ValueError)


def test_indexes_are_independent() -> None:
    store = IndexMetaStore()
    store.bind("docs@v1", BGE)
    store.bind("legal@v1", E5)
    store.bind("docs@v2", E5)  # a new index version may use another embedder
    assert store.get("docs@v1") == BGE
    assert store.get("legal@v1") == E5
    assert store.get("docs@v2") == E5
    with pytest.raises(EmbedderMismatchError):
        store.bind("legal@v1", BGE)


def test_records_survive_closing_and_reopening(tmp_path: Path) -> None:
    path = tmp_path / "meta" / "index-meta.sqlite"
    store = IndexMetaStore(path)
    store.bind("docs@v1", BGE)
    store.close()
    reopened = IndexMetaStore(path)
    assert reopened.get("docs@v1") == BGE
    with pytest.raises(EmbedderMismatchError):
        reopened.check("docs@v1", E5)


def test_forget_allows_an_index_to_be_rebuilt_with_another_embedder() -> None:
    store = IndexMetaStore()
    store.bind("docs@v1", BGE)
    store.forget("docs@v1")
    assert store.get("docs@v1") is None
    store.bind("docs@v1", E5)
    assert store.get("docs@v1") == E5
