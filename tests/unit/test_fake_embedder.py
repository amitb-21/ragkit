"""Tests for the deterministic FakeEmbedder."""

from __future__ import annotations

import numpy as np
import pytest

from ragkit import registry
from ragkit.embed.fake import FakeEmbedder
from ragkit.ports import Embedder


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


async def test_vectors_are_unit_norm_with_expected_shape() -> None:
    emb = FakeEmbedder(dim=64)
    texts = ["sick leave policy", "", "a", "Straße 日本語 émoji 😀", "word " * 500]
    vectors = await emb.embed_documents(texts)
    assert vectors.shape == (5, 64)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


async def test_same_text_gives_same_vector_across_instances_and_calls() -> None:
    a = await FakeEmbedder(dim=64).embed_query("medical certificate deadline")
    b = await FakeEmbedder(dim=64).embed_query("medical certificate deadline")
    again = await FakeEmbedder(dim=64).embed_documents(["medical certificate deadline"])
    assert a.shape == (64,)
    assert np.array_equal(a, b)
    assert np.array_equal(a, again[0])


async def test_query_and_document_embeddings_agree() -> None:
    emb = FakeEmbedder()
    doc = (await emb.embed_documents(["hello world"]))[0]
    query = await emb.embed_query("hello world")
    assert np.array_equal(doc, query)


async def test_texts_sharing_words_are_more_similar_than_unrelated_texts() -> None:
    emb = FakeEmbedder(dim=256)
    base, related, unrelated = await emb.embed_documents(
        [
            "sick leave needs a medical certificate within three days",
            "medical certificate for sick leave",
            "quarterly revenue forecast for the cloud division",
        ]
    )
    assert cosine(base, related) > 0.4
    assert cosine(base, related) > cosine(base, unrelated) + 0.3


async def test_case_and_punctuation_do_not_matter() -> None:
    emb = FakeEmbedder()
    a = await emb.embed_query("Sick Leave, Policy!")
    b = await emb.embed_query("sick leave policy")
    assert cosine(a, b) == pytest.approx(1.0, abs=1e-5)


async def test_empty_batch_returns_empty_matrix() -> None:
    vectors = await FakeEmbedder(dim=32).embed_documents([])
    assert vectors.shape == (0, 32)


def test_model_id_and_dim_identify_the_embedder() -> None:
    assert FakeEmbedder(dim=64).model_id != FakeEmbedder(dim=128).model_id
    assert FakeEmbedder(dim=64).dim == 64


def test_satisfies_the_embedder_port_and_is_registered() -> None:
    assert isinstance(FakeEmbedder(), Embedder)
    made = registry.create("embedder", {"type": "fake", "dim": 16})
    assert isinstance(made, FakeEmbedder)
    assert made.dim == 16
