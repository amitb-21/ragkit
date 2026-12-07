"""One contract suite, run against every VectorStore: what any store must do (design 22).

Add a store to ``FACTORIES`` and it must pass everything here before it can be swapped in.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ragkit.models import Chunk, EmbedderFingerprint, Filter
from ragkit.ports import VectorStore
from ragkit.stores.index_meta import EmbedderMismatchError
from ragkit.stores.vector.faiss_store import FaissVectorStore
from ragkit.stores.vector.memory_store import MemoryVectorStore

DIM = 16
FP = EmbedderFingerprint("test-model", DIM)
INDEX = "docs@v1"

# Stores whose writes are one transaction until save(): another process sees the last saved state,
# nothing of an unsaved change. The file stores commit chunk rows at once and vectors on save().
TRANSACTIONAL = {"pgvector"}

FACTORIES: dict[str, Callable[[Path, bool], VectorStore]] = {
    "memory": lambda path, recover: MemoryVectorStore(directory=path, recover=recover),
    "faiss": lambda path, recover: FaissVectorStore(path=path, recover=recover),
}


ALL_STORES = [*sorted(FACTORIES), pytest.param("pgvector", marks=pytest.mark.integration)]


@pytest.fixture(params=ALL_STORES)
def store_name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def open_store(
    store_name: str, request: pytest.FixtureRequest, tmp_path: Path
) -> Callable[[], VectorStore]:
    """Opens (or reopens) the store at one place, like restarting the process."""
    if store_name == "pgvector":
        return request.getfixturevalue("open_pg_store")  # type: ignore[no-any-return]
    factory = FACTORIES[store_name]
    return lambda recover=False: factory(tmp_path / "store", recover)


@pytest.fixture
def transactional(store_name: str) -> bool:
    return store_name in TRANSACTIONAL


def unit_vectors(n: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_chunks(n: int, prefix: str = "c", doc_size: int = 3, **metadata: Any) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{prefix}{i}",
            doc_id=f"{prefix}-doc{i // doc_size}",
            text=f"text of {prefix}{i}",
            embed_text=f"Title > text of {prefix}{i}",
            start=i * 10,
            end=i * 10 + 9,
            heading_path=("Leave Policy", "Sick Leave"),
            metadata={"source": f"{prefix}.md", "n": i, **metadata},
        )
        for i in range(n)
    ]


def brute_force(vectors: np.ndarray, query: np.ndarray, ids: list[str], k: int) -> list[str]:
    scores = vectors @ query
    return [ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


async def filled(
    store: VectorStore, n: int = 40, **metadata: Any
) -> tuple[list[Chunk], np.ndarray]:
    chunks, vectors = make_chunks(n, **metadata), unit_vectors(n)
    await store.upsert(INDEX, chunks, vectors, embedder=FP)
    return chunks, vectors


# --- search -----------------------------------------------------------------------------------


async def test_search_returns_the_nearest_vectors_in_the_right_order(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks, vectors = await filled(store)
    ids = [c.chunk_id for c in chunks]
    for seed in range(5):
        query = unit_vectors(1, seed=100 + seed)[0]
        results = await store.search(INDEX, query, 7)
        assert [r.chunk.chunk_id for r in results] == brute_force(vectors, query, ids, 7)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        assert np.allclose(scores, np.sort(vectors @ query)[::-1][:7], atol=1e-5)
        assert all(r.source == "dense" for r in results)


async def test_search_returns_the_full_chunk(open_store: Callable[[], VectorStore]) -> None:
    store = open_store()
    chunks, vectors = await filled(store, acl=["hr", "all-staff"])
    (top,) = await store.search(INDEX, vectors[5], 1)
    assert top.chunk == chunks[5]
    assert top.chunk.heading_path == ("Leave Policy", "Sick Leave")
    assert isinstance(top.chunk.heading_path, tuple)
    assert top.score == pytest.approx(1.0, abs=1e-5)


async def test_k_larger_than_the_index_returns_everything(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await filled(store, n=6)
    assert len(await store.search(INDEX, unit_vectors(1, seed=3)[0], 50)) == 6


async def test_k_must_be_positive_and_an_unknown_index_is_empty(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await filled(store, n=3)
    query = unit_vectors(1, seed=3)[0]
    with pytest.raises(ValueError, match="k"):
        await store.search(INDEX, query, 0)
    assert await store.search("never-built@v1", query, 5) == []


async def test_indexes_are_isolated(open_store: Callable[[], VectorStore]) -> None:
    store = open_store()
    chunks, vectors = await filled(store, n=5)
    other = make_chunks(5, prefix="o")
    await store.upsert("other@v1", other, unit_vectors(5, seed=9), embedder=FP)
    ids = {r.chunk.chunk_id for r in await store.search(INDEX, vectors[0], 20)}
    assert ids == {c.chunk_id for c in chunks}
    ids = {r.chunk.chunk_id for r in await store.search("other@v1", vectors[0], 20)}
    assert ids == {c.chunk_id for c in other}


# --- delete -----------------------------------------------------------------------------------


async def test_delete_by_document_removes_all_its_chunks(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks, vectors = await filled(store, n=9)  # three chunks per document
    await store.delete_doc(INDEX, "c-doc1")
    results = await store.search(INDEX, vectors[4], 20)
    got = {r.chunk.chunk_id for r in results}
    assert got == {c.chunk_id for c in chunks if c.doc_id != "c-doc1"}
    assert len(got) == 6


async def test_deleting_an_unknown_document_or_index_is_a_no_op(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await filled(store, n=4)
    await store.delete_doc(INDEX, "no-such-doc")
    await store.delete_doc("never-built@v1", "c-doc0")
    assert len(await store.search(INDEX, unit_vectors(1, seed=1)[0], 10)) == 4


async def test_a_deleted_document_can_be_added_again(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks, vectors = await filled(store, n=6)
    await store.delete_doc(INDEX, "c-doc0")
    docs = [c for c in chunks if c.doc_id == "c-doc0"]
    await store.upsert(INDEX, docs, vectors[:3], embedder=FP)
    assert len(await store.search(INDEX, vectors[0], 20)) == 6


# --- filters ----------------------------------------------------------------------------------


async def acl_store(open_store: Callable[[], VectorStore]) -> tuple[VectorStore, np.ndarray]:
    store = open_store()
    chunks = make_chunks(30)
    groups = [["hr"], ["eng"], ["hr", "eng"], ["all-staff"], []]
    chunks = [
        Chunk(
            c.chunk_id,
            c.doc_id,
            c.text,
            c.embed_text,
            c.start,
            c.end,
            c.heading_path,
            {**c.metadata, "acl": groups[i % 5], "kind": "policy" if i % 2 else "faq"},
        )
        for i, c in enumerate(chunks)
    ]
    vectors = unit_vectors(30)
    await store.upsert(INDEX, chunks, vectors, embedder=FP)
    return store, vectors


async def test_acl_any_of_filter_matches_chunks_sharing_a_group(
    open_store: Callable[[], VectorStore],
) -> None:
    store, vectors = await acl_store(open_store)
    results = await store.search(INDEX, vectors[0], 30, Filter(any_of={"acl": ["hr"]}))
    got = {r.chunk.chunk_id for r in results}
    assert got == {f"c{i}" for i in range(30) if i % 5 in (0, 2)}
    results = await store.search(
        INDEX, vectors[0], 30, Filter(any_of={"acl": ["eng", "all-staff"]})
    )
    assert {r.chunk.chunk_id for r in results} == {f"c{i}" for i in range(30) if i % 5 in (1, 2, 3)}


async def test_chunks_without_the_filtered_key_or_with_empty_acl_never_match(
    open_store: Callable[[], VectorStore],
) -> None:
    store, vectors = await acl_store(open_store)
    results = await store.search(
        INDEX, vectors[0], 30, Filter(any_of={"acl": ["hr", "eng", "all-staff"]})
    )
    assert not any(r.chunk.metadata["acl"] == [] for r in results)
    assert await store.search(INDEX, vectors[0], 30, Filter(any_of={"team": ["x"]})) == []
    assert await store.search(INDEX, vectors[0], 30, Filter(any_of={"acl": []})) == []


async def test_equals_filter_and_the_two_kinds_combine_with_and(
    open_store: Callable[[], VectorStore],
) -> None:
    store, vectors = await acl_store(open_store)
    policy = await store.search(INDEX, vectors[0], 30, Filter(equals={"kind": "policy"}))
    assert {r.chunk.chunk_id for r in policy} == {f"c{i}" for i in range(30) if i % 2}
    both = await store.search(
        INDEX, vectors[0], 30, Filter(equals={"kind": "policy"}, any_of={"acl": ["hr"]})
    )
    assert {r.chunk.chunk_id for r in both} == {
        f"c{i}" for i in range(30) if i % 2 and i % 5 in (0, 2)
    }
    assert await store.search(INDEX, vectors[0], 30, Filter(equals={"kind": "nope"})) == []


async def test_a_selective_filter_still_returns_k_results_in_order(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    n = 300
    chunks = [
        Chunk(
            f"c{i}",
            f"d{i}",
            f"t{i}",
            f"t{i}",
            0,
            1,
            (),
            {"acl": ["rare" if i % 50 == 7 else "common"]},
        )
        for i in range(n)
    ]
    vectors = unit_vectors(n)
    await store.upsert(INDEX, chunks, vectors, embedder=FP)
    query = unit_vectors(1, seed=77)[0]
    rare = [i for i in range(n) if i % 50 == 7]
    results = await store.search(INDEX, query, 5, Filter(any_of={"acl": ["rare"]}))
    expected = sorted(rare, key=lambda i: -float(vectors[i] @ query))[:5]
    assert [r.chunk.chunk_id for r in results] == [f"c{i}" for i in expected]


async def test_no_filter_means_no_restriction(open_store: Callable[[], VectorStore]) -> None:
    store, vectors = await acl_store(open_store)
    assert len(await store.search(INDEX, vectors[0], 100)) == 30
    assert len(await store.search(INDEX, vectors[0], 100, Filter())) == 30
    assert len(await store.search(INDEX, vectors[0], 100, None)) == 30


# --- re-upsert --------------------------------------------------------------------------------


async def test_upserting_the_same_chunk_id_replaces_it(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    _, vectors = await filled(store, n=10)
    replacement = Chunk("c3", "c-doc1", "NEW TEXT", "NEW EMBED", 1, 2, ("New",), {"source": "new"})
    new_vector = unit_vectors(1, seed=555)
    await store.upsert(INDEX, [replacement], new_vector, embedder=FP)

    results = await store.search(INDEX, new_vector[0], 50)
    assert len(results) == 10
    assert len({r.chunk.chunk_id for r in results}) == 10
    top = results[0]
    assert top.chunk == replacement
    assert top.score == pytest.approx(1.0, abs=1e-5)
    # The old vector no longer finds c3.
    old = await store.search(INDEX, vectors[3], 1)
    assert old[0].chunk.chunk_id != "c3" or old[0].chunk.text == "NEW TEXT"
    assert next(r for r in results if r.chunk.chunk_id == "c3").chunk.text == "NEW TEXT"


async def test_the_same_chunk_id_twice_in_one_upsert_is_rejected(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunk = make_chunks(1)[0]
    with pytest.raises(ValueError, match="duplicate"):
        await store.upsert(INDEX, [chunk, chunk], unit_vectors(2), embedder=FP)
    assert await store.search(INDEX, unit_vectors(1)[0], 5) == []


async def test_an_empty_upsert_does_nothing_and_binds_nothing(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await store.upsert(INDEX, [], np.zeros((0, DIM), dtype=np.float32), embedder=FP)
    other = EmbedderFingerprint("another-model", DIM)
    await store.upsert(INDEX, make_chunks(2), unit_vectors(2), embedder=other)  # not refused


# --- vectors of the wrong shape -----------------------------------------------------------------


async def test_a_vector_of_the_wrong_dimension_is_rejected(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks = make_chunks(3)
    with pytest.raises(ValueError, match=r"dimension|dim"):
        await store.upsert(INDEX, chunks, unit_vectors(3, dim=DIM + 1), embedder=FP)
    assert await store.search(INDEX, unit_vectors(1)[0], 5) == []  # nothing was stored

    await store.upsert(INDEX, chunks, unit_vectors(3), embedder=FP)
    with pytest.raises(ValueError, match=r"dimension|dim"):
        await store.upsert(INDEX, make_chunks(2, prefix="x"), unit_vectors(2, dim=8), embedder=FP)
    with pytest.raises(ValueError, match=r"dimension|dim"):
        await store.search(INDEX, unit_vectors(1, dim=DIM * 2)[0], 3)
    with pytest.raises(ValueError, match=r"dimension|dim|shape"):
        await store.search(INDEX, unit_vectors(2)[:, :], 3)  # a matrix is not a query vector
    assert len(await store.search(INDEX, unit_vectors(1)[0], 10)) == 3


async def test_vectors_must_match_the_chunks_and_be_finite(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    with pytest.raises(ValueError, match="vectors"):
        await store.upsert(INDEX, make_chunks(3), unit_vectors(2), embedder=FP)
    with pytest.raises(ValueError, match="vectors"):
        await store.upsert(INDEX, make_chunks(3), unit_vectors(3)[0], embedder=FP)
    bad = unit_vectors(3)
    bad[1, 2] = np.nan
    with pytest.raises(ValueError, match=r"finite|NaN"):
        await store.upsert(INDEX, make_chunks(3), bad, embedder=FP)


# --- the embedder is bound on the first upsert ----------------------------------------------------


async def test_a_later_upsert_with_a_different_embedder_is_refused_with_a_reindex_error(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    _, vectors = await filled(store, n=5)
    other = EmbedderFingerprint("other-model", DIM)
    with pytest.raises(EmbedderMismatchError, match="re-index") as exc:
        await store.upsert(
            INDEX, make_chunks(2, prefix="y"), unit_vectors(2, seed=8), embedder=other
        )
    assert "test-model" in str(exc.value) and "other-model" in str(exc.value)
    assert len(await store.search(INDEX, vectors[0], 20)) == 5  # nothing was added


async def test_the_embedder_dimension_prefixes_and_normalisation_are_all_part_of_the_binding(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await filled(store, n=3)
    variants = [
        (EmbedderFingerprint("test-model", 32), unit_vectors(2, dim=32)),
        (EmbedderFingerprint("test-model", DIM, "q: "), unit_vectors(2)),
        (EmbedderFingerprint("test-model", DIM, "", "d: "), unit_vectors(2)),
        (EmbedderFingerprint("test-model", DIM, "", "", False), unit_vectors(2)),
    ]
    for fingerprint, vectors in variants:
        with pytest.raises(EmbedderMismatchError, match="re-index"):
            await store.upsert(INDEX, make_chunks(2, prefix="z"), vectors, embedder=fingerprint)


async def test_the_same_embedder_can_keep_adding_and_other_indexes_bind_independently(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await filled(store, n=3)
    await store.upsert(INDEX, make_chunks(2, prefix="more"), unit_vectors(2, seed=4), embedder=FP)
    other = EmbedderFingerprint("other-model", 32)
    await store.upsert(
        "legal@v1", make_chunks(2, prefix="l"), unit_vectors(2, dim=32), embedder=other
    )
    assert len(await store.search(INDEX, unit_vectors(1)[0], 20)) == 5
    assert len(await store.search("legal@v1", unit_vectors(1, dim=32)[0], 20)) == 2


# --- persistence ------------------------------------------------------------------------------


async def test_save_and_reload_give_identical_results(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    await filled(store, n=40, acl=["hr"])
    await store.delete_doc(INDEX, "c-doc2")
    await store.upsert(
        INDEX,
        [Chunk("c7", "c-doc2", "replaced", "replaced", 1, 2, (), {"acl": ["hr"]})],
        unit_vectors(1, seed=21),
        embedder=FP,
    )
    queries = [unit_vectors(1, seed=200 + i)[0] for i in range(6)]
    flt = Filter(any_of={"acl": ["hr"]})
    before = [await store.search(INDEX, q, 10, flt) for q in queries]
    await store.save()

    reloaded = open_store()
    after = [await reloaded.search(INDEX, q, 10, flt) for q in queries]
    for old, new in zip(before, after, strict=True):
        assert [r.chunk for r in old] == [r.chunk for r in new]
        assert np.allclose([r.score for r in old], [r.score for r in new], atol=1e-6)


async def test_a_reloaded_store_keeps_working_and_remembers_its_embedder(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    _, vectors = await filled(store, n=10)
    await store.save()
    reloaded = open_store()
    await reloaded.upsert(INDEX, make_chunks(2, prefix="new"), unit_vectors(2, seed=5), embedder=FP)
    await reloaded.delete_doc(INDEX, "c-doc0")
    assert len(await reloaded.search(INDEX, vectors[5], 50)) == 9
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        await reloaded.upsert(
            INDEX,
            make_chunks(1, prefix="q"),
            unit_vectors(1),
            embedder=EmbedderFingerprint("m2", DIM),
        )


async def test_changes_after_the_last_save_never_leave_the_store_inconsistent(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks, vectors = await filled(store, n=12)
    await store.save()
    await store.upsert(INDEX, make_chunks(3, prefix="late"), unit_vectors(3, seed=6), embedder=FP)
    await store.delete_doc(INDEX, "c-doc0")
    # (no save: as if the process died here)

    reopened = open_store(recover=True)
    results = await reopened.search(INDEX, vectors[5], 100)
    known = {c.chunk_id: c for c in chunks}
    for r in results:
        if r.chunk.chunk_id in known:
            assert r.chunk == known[r.chunk.chunk_id]
        else:
            assert r.chunk.chunk_id.startswith("late")
    assert len({r.chunk.chunk_id for r in results}) == len(results)
    # And it is fully usable: re-adding what may have been lost brings it to a clean state.
    await reopened.upsert(INDEX, chunks, vectors, embedder=FP)
    await reopened.upsert(
        INDEX, make_chunks(3, prefix="late"), unit_vectors(3, seed=6), embedder=FP
    )
    final = await reopened.search(INDEX, vectors[0], 100)
    assert len(final) == 15


def test_every_store_satisfies_the_port(tmp_path: Path) -> None:
    for name, factory in FACTORIES.items():
        assert isinstance(factory(tmp_path / name, False), VectorStore), name


# --- listing and the query-side embedder check ------------------------------------------------


async def test_list_chunks_returns_every_chunk_in_insertion_order(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks, vectors = await filled(store, n=12)
    assert await store.list_chunks(INDEX) == chunks
    assert await store.list_chunks("never-built@v1") == []
    await store.upsert(INDEX, [chunks[3]], vectors[3:4], embedder=FP)  # replaced: now the newest
    await store.save()
    expected = [*chunks[:3], *chunks[4:], chunks[3]]
    assert await store.list_chunks(INDEX) == expected
    assert await open_store().list_chunks(INDEX) == expected


async def test_list_chunks_leaves_out_deleted_documents(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    chunks, _ = await filled(store, n=12)
    await store.delete_doc(INDEX, chunks[0].doc_id)
    remaining = [c for c in chunks if c.doc_id != chunks[0].doc_id]
    assert await store.list_chunks(INDEX) == remaining


async def test_check_embedder_refuses_only_a_different_one(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    other = EmbedderFingerprint("other-model", DIM)
    await store.check_embedder(INDEX, other)  # nothing built yet: nothing to compare with
    await filled(store, n=3)
    await store.save()
    for opened in (store, open_store()):
        await opened.check_embedder(INDEX, FP)
        with pytest.raises(EmbedderMismatchError, match="re-index"):
            await opened.check_embedder(INDEX, other)


# --- readers and the writer's recovery --------------------------------------------------------


async def test_opening_for_reading_during_an_unsaved_write_loses_no_chunks(
    open_store: Callable[..., VectorStore], transactional: bool
) -> None:
    writer = open_store(recover=True)
    chunks, vectors = make_chunks(15), unit_vectors(15)
    await writer.upsert(INDEX, chunks[:10], vectors[:10], embedder=FP)
    await writer.save()
    await writer.upsert(INDEX, chunks[10:], vectors[10:], embedder=FP)  # not saved yet

    reader = open_store()
    assert await reader.list_chunks(INDEX) == (chunks[:10] if transactional else chunks)
    seen = {r.chunk.chunk_id for r in await reader.search(INDEX, vectors[0], 50)}
    assert seen == {c.chunk_id for c in chunks[:10]}

    await writer.save()
    after = open_store()
    assert await after.list_chunks(INDEX) == chunks
    assert len(await after.search(INDEX, vectors[0], 50)) == 15


async def test_opening_for_reading_before_the_first_save_loses_no_chunks(
    open_store: Callable[..., VectorStore], transactional: bool
) -> None:
    writer = open_store(recover=True)
    chunks, vectors = await filled(writer, n=6)
    reader = open_store()
    assert await reader.search(INDEX, vectors[0], 5) == []
    if transactional:
        assert await reader.list_chunks(INDEX) == []
    await writer.save()
    assert len(await open_store().search(INDEX, vectors[0], 50)) == len(chunks)


async def test_a_reader_still_gets_k_results_while_the_writer_replaces_chunks(
    open_store: Callable[..., VectorStore], transactional: bool
) -> None:
    writer = open_store(recover=True)
    chunks, vectors = await filled(writer, n=20, acl=["hr"])
    await writer.save()
    await writer.upsert(INDEX, chunks[:12], vectors[:12], embedder=FP)  # not saved yet

    reader = open_store()  # file stores: the vectors of the first 12 chunks have lost their rows
    untouched = {c.chunk_id for c in chunks[12:]}
    for flt in (None, Filter(any_of={"acl": ["hr"]})):
        results = await reader.search(INDEX, vectors[0], 8, flt)
        if transactional:  # the whole saved index is still there, untouched by the writer
            saved = await reader.search(INDEX, vectors[0], 50, flt)
            assert {r.chunk.chunk_id for r in saved} == {c.chunk_id for c in chunks}
            assert len(results) == 8
        else:
            assert {r.chunk.chunk_id for r in results} == untouched
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        assert len(await reader.search(INDEX, vectors[0], 3, flt)) == 3


async def test_a_writer_opening_after_a_crash_drops_what_was_never_saved(
    open_store: Callable[..., VectorStore],
) -> None:
    crashed = open_store(recover=True)
    chunks, vectors = make_chunks(9), unit_vectors(9)
    await crashed.upsert(INDEX, chunks[:5], vectors[:5], embedder=FP)
    await crashed.save()
    await crashed.upsert(INDEX, chunks[5:], vectors[5:], embedder=FP)
    await crashed.upsert("never-saved@v1", chunks[:2], vectors[:2], embedder=FP)

    writer = open_store(recover=True)
    assert await writer.list_chunks(INDEX) == chunks[:5]
    assert await writer.list_chunks("never-saved@v1") == []


# --- index generations and refresh (design 17: how a running server sees new documents) ----------


async def test_the_generation_counts_saved_changes_per_index(
    open_store: Callable[[], VectorStore],
) -> None:
    store = open_store()
    other = "other@v1"
    assert await store.generation(INDEX) == 0
    await store.upsert(INDEX, make_chunks(3), unit_vectors(3), embedder=FP)
    assert await store.generation(INDEX) == 0  # nothing is committed before save()
    await store.save()
    assert await store.generation(INDEX) == 1
    await store.save()
    assert await store.generation(INDEX) == 1  # nothing changed
    await store.delete_doc(INDEX, "c-doc0")
    await store.save()
    assert await store.generation(INDEX) == 2
    await store.delete_doc(INDEX, "no-such-doc")
    await store.save()
    assert await store.generation(INDEX) == 2
    assert await store.generation(other) == 0


async def test_another_process_sees_the_generation_after_the_save(
    open_store: Callable[[], VectorStore],
) -> None:
    writer, reader = open_store(), open_store()
    await writer.upsert(INDEX, make_chunks(3), unit_vectors(3), embedder=FP)
    assert await reader.generation(INDEX) == 0
    await writer.save()
    assert await reader.generation(INDEX) == 1
    await open_store().save()  # a store that changed nothing does not move it
    assert await reader.generation(INDEX) == 1


async def test_refresh_shows_a_reader_what_the_writer_saved(
    open_store: Callable[[], VectorStore],
) -> None:
    writer = open_store()
    first, vectors = make_chunks(3, "a"), unit_vectors(3, seed=1)
    await writer.upsert(INDEX, first, vectors, embedder=FP)
    await writer.save()
    reader = open_store()
    query = unit_vectors(1, seed=9)[0]
    assert len(await reader.search(INDEX, query, 10)) == 3

    more = make_chunks(3, "b")
    await writer.upsert(INDEX, more, unit_vectors(3, seed=2), embedder=FP)
    await writer.delete_doc(INDEX, "a-doc0")
    await writer.save()
    await reader.refresh(INDEX)
    found = {r.chunk.chunk_id for r in await reader.search(INDEX, query, 10)}
    assert found == {"b0", "b1", "b2"}


async def test_refresh_finds_an_index_created_after_the_reader_opened(
    open_store: Callable[[], VectorStore],
) -> None:
    reader = open_store()
    assert await reader.search(INDEX, unit_vectors(1)[0], 5) == []
    writer = open_store()
    await writer.upsert(INDEX, make_chunks(3), unit_vectors(3), embedder=FP)
    await writer.save()
    await reader.refresh(INDEX)
    assert len(await reader.search(INDEX, unit_vectors(1)[0], 5)) == 3
    await reader.refresh("never-built@v1")  # nothing to load, and no error
