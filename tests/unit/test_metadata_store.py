"""Tests for the SQLite chunk/metadata store that sits next to the vector indexes."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.models import Chunk, Filter
from ragkit.stores.metadata import MetadataStore


def chunk(chunk_id: str, doc_id: str = "d", text: str | None = None, **metadata: object) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text or f"text {chunk_id}",
        embed_text=f"Title > {text or chunk_id}",
        start=3,
        end=9,
        heading_path=("A", "B"),
        metadata=dict(metadata),
    )


def test_chunks_round_trip_exactly() -> None:
    store = MetadataStore()
    original = chunk("c1", acl=["hr", "eng"], n=3, flag=True, note=None, nested={"a": [1, 2]})
    _, (new_id,) = store.replace_chunks("i", [original])
    assert store.get_chunks("i", [new_id]) == {new_id: original}
    assert isinstance(store.get_chunks("i", [new_id])[new_id].heading_path, tuple)


def test_ids_are_assigned_in_order_and_replaced_chunks_get_new_ids() -> None:
    store = MetadataStore()
    old, ids = store.replace_chunks("i", [chunk("a"), chunk("b"), chunk("c")])
    assert old == []
    assert ids == sorted(ids) and len(set(ids)) == 3
    old2, ids2 = store.replace_chunks("i", [chunk("b", text="new")])
    assert old2 == [ids[1]]
    assert ids2[0] > max(ids)
    assert store.count("i") == 3
    assert store.get_chunks("i", [ids2[0]])[ids2[0]].text == "new"
    assert store.get_chunks("i", [ids[1]]) == {}


def test_ids_are_never_reused_after_deletes() -> None:
    store = MetadataStore()
    _, first = store.replace_chunks("i", [chunk("a"), chunk("b")])
    store.delete_doc("i", "d")
    _, second = store.replace_chunks("i", [chunk("c")])
    assert second[0] > max(first)


def test_delete_doc_returns_the_removed_ids_and_only_touches_that_document() -> None:
    store = MetadataStore()
    _, ids = store.replace_chunks("i", [chunk("a", "d1"), chunk("b", "d1"), chunk("c", "d2")])
    assert sorted(store.delete_doc("i", "d1")) == ids[:2]
    assert store.all_ids("i") == [ids[2]]
    assert store.delete_doc("i", "nope") == []
    assert store.delete_doc("nope", "d1") == []


def test_indexes_are_isolated_and_deletable() -> None:
    store = MetadataStore()
    store.replace_chunks("one", [chunk("a")])
    store.replace_chunks("two", [chunk("a")])  # the same chunk id in another index is fine
    assert store.count("one") == store.count("two") == 1
    assert store.index_names() == ["one", "two"]
    store.delete_index("one")
    assert store.index_names() == ["two"]
    assert store.count("one") == 0


def test_a_duplicate_chunk_id_in_one_batch_is_rejected_and_nothing_is_written() -> None:
    store = MetadataStore()
    with pytest.raises(ValueError, match="duplicate"):
        store.replace_chunks("i", [chunk("a"), chunk("a")])
    assert store.count("i") == 0


def test_matching_ids_apply_the_filter_semantics() -> None:
    store = MetadataStore()
    _, ids = store.replace_chunks(
        "i",
        [
            chunk("a", acl=["hr"], kind="faq"),
            chunk("b", acl=["eng"], kind="faq"),
            chunk("c", acl=["hr", "eng"], kind="policy"),
            chunk("d", kind="policy"),
        ],
    )
    assert store.matching_ids("i", None) is None
    assert store.matching_ids("i", Filter()) is None
    assert sorted(store.matching_ids("i", Filter(any_of={"acl": ["hr"]})) or []) == [ids[0], ids[2]]
    assert store.matching_ids("i", Filter(equals={"kind": "x"})) == []
    assert sorted(
        store.matching_ids("i", Filter(equals={"kind": "policy"}, any_of={"acl": ["eng"]})) or []
    ) == [ids[2]]


def test_delete_ids_and_get_chunks_skip_unknown_ids() -> None:
    store = MetadataStore()
    _, ids = store.replace_chunks("i", [chunk("a"), chunk("b")])
    store.delete_ids("i", [ids[0], 99999])
    assert store.all_ids("i") == [ids[1]]
    assert store.get_chunks("i", [ids[0], ids[1], 12345]).keys() == {ids[1]}
    assert store.get_chunks("i", []) == {}


def test_many_chunks_work_beyond_the_sqlite_variable_limit() -> None:
    store = MetadataStore()
    chunks = [chunk(f"c{i}", doc_id=f"d{i % 7}") for i in range(2500)]
    _, ids = store.replace_chunks("i", chunks)
    assert len(store.get_chunks("i", ids)) == 2500
    old, _ = store.replace_chunks("i", chunks)  # replace all of them
    assert len(old) == 2500
    assert store.count("i") == 2500


def test_rows_survive_closing_and_reopening(tmp_path: Path) -> None:
    path = tmp_path / "db" / "metadata.sqlite"
    store = MetadataStore(path)
    _, ids = store.replace_chunks("i", [chunk("a", acl=["hr"])])
    store.close()
    again = MetadataStore(path)
    assert again.get_chunks("i", ids)[ids[0]].metadata == {"acl": ["hr"]}
    _, more = again.replace_chunks("i", [chunk("b")])
    assert more[0] > ids[0]
