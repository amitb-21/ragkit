"""Tests for the embedding cache and the caching embedder wrapper."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from ragkit.embed.cache import CachedEmbedder, EmbeddingCache
from ragkit.embed.fake import FakeEmbedder
from ragkit.embed.fingerprint import cache_key
from ragkit.models import EmbedderFingerprint
from ragkit.ports import Embedder


class Counting(FakeEmbedder):
    """A FakeEmbedder that records the texts it is asked to embed."""

    def __init__(
        self,
        dim: int = 64,
        query_prefix: str = "",
        document_prefix: str = "",
        normalize: bool = True,
    ) -> None:
        super().__init__(dim=dim)
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.normalize = normalize
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def fingerprint(self) -> EmbedderFingerprint:
        return EmbedderFingerprint(
            self.model_id, self.dim, self.query_prefix, self.document_prefix, self.normalize
        )

    async def embed_documents(self, texts: Any) -> np.ndarray:
        self.doc_calls.append(list(texts))
        return await super().embed_documents([self.document_prefix + t for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        self.query_calls.append(text)
        return await super().embed_query(self.query_prefix + text)


def cached(inner: Counting, path: str | Path = ":memory:") -> CachedEmbedder:
    return CachedEmbedder(inner, EmbeddingCache(path))


async def test_second_call_for_the_same_text_returns_the_stored_vector_without_the_model() -> None:
    inner = Counting()
    emb = cached(inner)
    first = await emb.embed_documents(["sick leave", "annual leave"])
    again = await emb.embed_documents(["sick leave", "annual leave"])
    assert len(inner.doc_calls) == 1
    assert np.array_equal(first, again)
    assert np.array_equal(first, await inner.embed_documents(["sick leave", "annual leave"]))


async def test_a_different_model_id_is_a_cache_miss() -> None:
    cache = EmbeddingCache()
    small, large = Counting(dim=64), Counting(dim=128)
    await CachedEmbedder(small, cache).embed_documents(["same text"])
    await CachedEmbedder(large, cache).embed_documents(["same text"])
    assert small.doc_calls == [["same text"]]
    assert large.doc_calls == [["same text"]]  # not served from the other model's vector
    await CachedEmbedder(large, cache).embed_documents(["same text"])
    assert len(large.doc_calls) == 1


async def test_query_and_document_roles_are_cached_separately() -> None:
    inner = Counting(query_prefix="q: ", document_prefix="d: ")
    emb = cached(inner)
    doc = (await emb.embed_documents(["text"]))[0]
    query = await emb.embed_query("text")
    assert inner.query_calls == ["text"]  # the document vector was not reused for the query
    assert not np.array_equal(doc, query)
    assert np.array_equal(await emb.embed_query("text"), query)
    assert inner.query_calls == ["text"]


async def test_a_different_prefix_or_normalisation_is_a_miss() -> None:
    cache = EmbeddingCache()
    base = Counting(document_prefix="passage: ")
    await CachedEmbedder(base, cache).embed_documents(["text"])
    other_prefix = Counting(document_prefix="doc: ")
    await CachedEmbedder(other_prefix, cache).embed_documents(["text"])
    other_norm = Counting(document_prefix="passage: ", normalize=False)
    await CachedEmbedder(other_norm, cache).embed_documents(["text"])
    assert len(other_prefix.doc_calls) == 1
    assert len(other_norm.doc_calls) == 1
    same = Counting(document_prefix="passage: ")
    await CachedEmbedder(same, cache).embed_documents(["text"])
    assert same.doc_calls == []


async def test_only_misses_reach_the_model_duplicates_once_and_order_is_kept() -> None:
    inner = Counting()
    emb = cached(inner)
    await emb.embed_documents(["b"])
    vectors = await emb.embed_documents(["a", "b", "c", "a"])
    assert inner.doc_calls[-1] == ["a", "c"]
    assert vectors.shape == (4, 64)
    assert np.array_equal(vectors[0], vectors[3])
    expected = await inner.embed_documents(["a", "b", "c"])
    assert np.array_equal(vectors[:3], expected)


async def test_hit_and_miss_counters() -> None:
    emb = cached(Counting())
    await emb.embed_documents(["a", "b"])
    await emb.embed_documents(["a", "b", "c"])
    assert (emb.hits, emb.misses) == (2, 3)


async def test_empty_batch_does_not_call_the_model() -> None:
    inner = Counting()
    emb = cached(inner)
    out = await emb.embed_documents([])
    assert out.shape == (0, 64)
    assert inner.doc_calls == []


async def test_vectors_survive_closing_and_reopening_the_cache_file(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "emb.sqlite"
    first_inner = Counting()
    first = cached(first_inner, path)
    vectors = await first.embed_documents(["persisted text"])
    first.cache.close()

    second_inner = Counting()
    second = cached(second_inner, path)
    again = await second.embed_documents(["persisted text"])
    assert second_inner.doc_calls == []
    assert np.array_equal(vectors, again)


async def test_a_stored_vector_with_the_wrong_size_is_ignored_and_replaced(
    tmp_path: Path,
) -> None:
    path = tmp_path / "emb.sqlite"
    inner = Counting()
    emb = cached(inner, path)
    await emb.embed_documents(["text"])
    key = cache_key(inner.fingerprint, "document", "text")
    emb.cache.close()
    db = sqlite3.connect(path)
    db.execute("UPDATE embeddings SET vec = ? WHERE key = ?", (b"\x00" * 7, key))
    db.commit()
    db.close()

    inner2 = Counting()
    emb2 = cached(inner2, path)
    vectors = await emb2.embed_documents(["text"])
    assert inner2.doc_calls == [["text"]]
    assert vectors.shape == (1, 64)
    await emb2.embed_documents(["text"])
    assert len(inner2.doc_calls) == 1


def test_cache_keys_depend_on_model_role_prefix_normalisation_and_text() -> None:
    fp = EmbedderFingerprint("m", 8, "q: ", "d: ", True)
    base = cache_key(fp, "document", "text")
    assert base == cache_key(fp, "document", "text")
    assert len(base) == 64
    variants = [
        cache_key(fp, "query", "text"),
        cache_key(fp, "document", "other"),
        cache_key(EmbedderFingerprint("m2", 8, "q: ", "d: ", True), "document", "text"),
        cache_key(EmbedderFingerprint("m", 16, "q: ", "d: ", True), "document", "text"),
        cache_key(EmbedderFingerprint("m", 8, "q: ", "d2: ", True), "document", "text"),
        cache_key(EmbedderFingerprint("m", 8, "q: ", "d: ", False), "document", "text"),
    ]
    assert len({base, *variants}) == len(variants) + 1
    # The query prefix does not change a document key, nor the document prefix a query key.
    assert cache_key(EmbedderFingerprint("m", 8, "other", "d: ", True), "document", "text") == base
    query = cache_key(fp, "query", "text")
    assert cache_key(EmbedderFingerprint("m", 8, "q: ", "other", True), "query", "text") == query


def test_the_wrapper_satisfies_the_embedder_port_and_delegates_identity() -> None:
    inner = Counting(dim=32)
    emb = cached(inner)
    assert isinstance(emb, Embedder)
    assert emb.model_id == inner.model_id
    assert emb.dim == 32
    assert emb.fingerprint == inner.fingerprint
