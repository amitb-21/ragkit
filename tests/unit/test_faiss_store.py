"""FAISS-specific tests: exactness against brute force, the on-disk layout, crash recovery.

The behaviour every store shares is in tests/contract; this file checks what is particular to the
FAISS adapter (``IndexIDMap`` over ``IndexFlatIP``, files under one directory).
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from ragkit.models import Chunk, EmbedderFingerprint, Filter
from ragkit.stores.vector.faiss_store import FaissVectorStore
from ragkit.stores.vector.memory_store import MemoryVectorStore

DIM = 32
FP = EmbedderFingerprint("test-model", DIM)
INDEX = "docs@v1"


def random_unit(n: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, DIM)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def chunks_for(n: int) -> list[Chunk]:
    return [
        Chunk(
            f"c{i}",
            f"d{i // 4}",
            f"t{i}",
            f"t{i}",
            0,
            1,
            ("H",),
            {"acl": [("hr", "eng", "ops")[i % 3]], "n": i},
        )
        for i in range(n)
    ]


async def test_faiss_equals_brute_force_on_1000_random_vectors(tmp_path: Path) -> None:
    n = 1000
    vectors, chunks = random_unit(n, seed=1), chunks_for(n)
    faiss_store = FaissVectorStore(path=tmp_path / "faiss")
    reference = MemoryVectorStore()
    await faiss_store.upsert(INDEX, chunks, vectors, embedder=FP)
    await reference.upsert(INDEX, chunks, vectors, embedder=FP)

    for seed, k in [(10, 1), (11, 5), (12, 10), (13, 50), (14, 200), (15, 1000)]:
        query = random_unit(1, seed=seed)[0]
        got = await faiss_store.search(INDEX, query, k)
        expected = np.argsort(-(vectors @ query), kind="stable")[:k]
        assert [r.chunk.chunk_id for r in got] == [f"c{i}" for i in expected]
        assert np.allclose([r.score for r in got], (vectors @ query)[expected], atol=1e-5)
        same = await reference.search(INDEX, query, k)
        assert [r.chunk.chunk_id for r in got] == [r.chunk.chunk_id for r in same]


async def test_filtered_faiss_search_equals_filtered_brute_force(tmp_path: Path) -> None:
    n = 1000
    vectors, chunks = random_unit(n, seed=2), chunks_for(n)
    store = FaissVectorStore(path=tmp_path / "faiss")
    await store.upsert(INDEX, chunks, vectors, embedder=FP)
    allowed = [i for i in range(n) if i % 3 == 1]  # acl "eng"
    for seed in (20, 21, 22):
        query = random_unit(1, seed=seed)[0]
        got = await store.search(INDEX, query, 25, Filter(any_of={"acl": ["eng"]}))
        expected = sorted(allowed, key=lambda i: -float(vectors[i] @ query))[:25]
        assert [r.chunk.chunk_id for r in got] == [f"c{i}" for i in expected]


async def test_the_index_is_an_idmap_over_flat_inner_product_and_files_stay_in_the_directory(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "data" / "indexes"
    store = FaissVectorStore(path=directory)
    await store.upsert(INDEX, chunks_for(10), random_unit(10, seed=3), embedder=FP)
    await store.delete_doc(INDEX, "d0")
    await store.save()

    files = sorted(p.name for p in directory.iterdir())
    assert "metadata.sqlite" in files
    assert "index-meta.sqlite" in files
    faiss_files = [f for f in files if f.endswith(".faiss")]
    assert len(faiss_files) == 1
    index = faiss.read_index(str(directory / faiss_files[0]))
    assert type(index).__name__ == "IndexIDMap"
    assert type(faiss.downcast_index(index.index)).__name__ == "IndexFlatIP"
    assert (index.d, index.ntotal) == (DIM, 6)  # four chunks of d0 were removed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data"]  # nothing escaped


async def test_the_default_location_is_under_data_which_git_ignores() -> None:
    root = Path(__file__).resolve().parents[2]
    ignore = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/" in ignore
    assert "*.faiss" in ignore
    import inspect

    default = inspect.signature(FaissVectorStore).parameters["path"].default
    assert Path(default).parts[0] == "data"


async def test_unsaved_changes_are_dropped_on_reopen_and_saved_ones_survive(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "store"
    store = FaissVectorStore(path=directory)
    first = chunks_for(8)
    vectors = random_unit(8, seed=4)
    await store.upsert(INDEX, first, vectors, embedder=FP)
    await store.save()
    late = [Chunk("late0", "late", "t", "t", 0, 1, (), {})]
    await store.upsert(INDEX, late, random_unit(1, seed=5), embedder=FP)

    reopened = FaissVectorStore(path=directory, recover=True)
    assert await reopened.list_chunks(INDEX) == first
    ids = {r.chunk.chunk_id for r in await reopened.search(INDEX, vectors[0], 50)}
    assert ids == {c.chunk_id for c in first}  # the unsaved chunk and its row are gone together


async def test_an_index_that_was_never_saved_is_empty_after_reopen(tmp_path: Path) -> None:
    directory = tmp_path / "store"
    store = FaissVectorStore(path=directory)
    await store.upsert(INDEX, chunks_for(3), random_unit(3, seed=6), embedder=FP)
    reopened = FaissVectorStore(path=directory, recover=True)
    assert await reopened.list_chunks(INDEX) == []
    assert await reopened.search(INDEX, random_unit(1, seed=7)[0], 5) == []
    await reopened.upsert(INDEX, chunks_for(3), random_unit(3, seed=6), embedder=FP)
    assert len(await reopened.search(INDEX, random_unit(1, seed=7)[0], 5)) == 3


async def test_index_names_with_special_characters_get_safe_file_names(tmp_path: Path) -> None:
    directory = tmp_path / "store"
    store = FaissVectorStore(path=directory)
    name = "legal docs/2024@v3"
    await store.upsert(name, chunks_for(3), random_unit(3, seed=8), embedder=FP)
    await store.save()
    assert all(p.parent == directory for p in directory.iterdir())
    reopened = FaissVectorStore(path=directory)
    assert len(await reopened.search(name, random_unit(1, seed=9)[0], 5)) == 3


async def test_replacing_chunks_keeps_the_faiss_vector_count_equal_to_the_rows(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "store"
    store = FaissVectorStore(path=directory)
    chunks, vectors = chunks_for(20), random_unit(20, seed=10)
    await store.upsert(INDEX, chunks, vectors, embedder=FP)
    await store.upsert(INDEX, chunks[:5], random_unit(5, seed=11), embedder=FP)
    await store.delete_doc(INDEX, "d1")
    await store.save()
    index = faiss.read_index(str(next(directory.glob("*.faiss"))))
    assert index.ntotal == 20 - 4
    assert len(await store.search(INDEX, vectors[0], 100)) == 16
