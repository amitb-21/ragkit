"""Tests for the sentence-transformers embedder (a stub model: nothing is downloaded).

The one real-model test is marked slow.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

import ragkit.embed.sentence_transformers as st_module
from ragkit import registry
from ragkit.embed.sentence_transformers import SentenceTransformerEmbedder
from ragkit.models import EmbedderFingerprint
from ragkit.ports import Embedder

HASH = "a" * 40
BGE_QUERY = "Represent this sentence for searching relevant passages: "


class StubModel:
    """Looks like a SentenceTransformer: records every encode call, returns scaled vectors."""

    def __init__(self, dim: int = 8, max_seq_length: int = 512) -> None:
        self.dim = dim
        self.max_seq_length = max_seq_length
        self.calls: list[list[str]] = []
        self.threads: list[int] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    @staticmethod
    def raw_vector(text: str, dim: int) -> np.ndarray:
        seed = int.from_bytes(text.encode("utf-8")[:8].ljust(8, b"\0"), "big") % (2**32)
        return np.random.default_rng(seed).normal(size=dim).astype(np.float32) * 3.0

    def encode(self, sentences: Sequence[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(list(sentences))
        self.threads.append(threading.get_ident())
        assert kwargs.get("convert_to_numpy") is True
        assert kwargs.get("show_progress_bar") is False
        return np.stack([self.raw_vector(s, self.dim) for s in sentences])


def make(stub: StubModel | None = None, **kw: Any) -> tuple[SentenceTransformerEmbedder, StubModel]:
    stub = stub or StubModel()
    seen: dict[str, Any] = {}

    def loader(**kwargs: Any) -> StubModel:
        seen.update(kwargs)
        return stub

    params: dict[str, Any] = {"dim": stub.dim, "max_seq_length": stub.max_seq_length}
    params.update(kw)
    embedder = SentenceTransformerEmbedder(loader=loader, **params)
    stub.load_kwargs = seen  # type: ignore[attr-defined]
    return embedder, stub


# --- load-time checks -------------------------------------------------------------------------


def test_dim_must_match_the_loaded_model() -> None:
    stub = StubModel(dim=768)
    with pytest.raises(ValueError, match=r"embedder\.dim is 384.*768-dimensional"):
        SentenceTransformerEmbedder(
            model="some/model", dim=384, max_seq_length=512, loader=lambda **_: stub
        )


def test_max_seq_length_must_match_the_loaded_model() -> None:
    stub = StubModel(dim=8, max_seq_length=256)
    with pytest.raises(ValueError, match=r"embedder\.max_seq_length is 512.*256"):
        SentenceTransformerEmbedder(
            model="some/model", dim=8, max_seq_length=512, loader=lambda **_: stub
        )


def test_loader_receives_the_model_device_and_revision() -> None:
    _, stub = make(model="org/model", device="cpu", revision="v1.0")
    seen = stub.load_kwargs  # type: ignore[attr-defined]
    assert seen["model"] == "org/model"
    assert seen["device"] == "cpu"
    assert seen["revision"] == "v1.0"
    assert seen["trust_remote_code"] is False


@pytest.mark.parametrize(("cuda", "expected"), [(True, "cuda"), (False, "cpu")])
def test_device_auto_uses_the_gpu_only_where_torch_can_see_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cuda: bool, expected: str
) -> None:
    monkeypatch.setattr(st_module, "_cuda_available", lambda: cuda)
    with caplog.at_level(logging.INFO, logger=st_module.logger.name):
        _, stub = make(device="auto")
    assert stub.load_kwargs["device"] == expected  # type: ignore[attr-defined]
    assert expected in caplog.text  # which one was chosen is in the log


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1", "mps"])
def test_an_explicit_device_is_passed_on_unchanged_without_asking_torch(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    def never() -> bool:
        raise AssertionError("torch was asked")

    monkeypatch.setattr(st_module, "_cuda_available", never)
    _, stub = make(device=device)
    assert stub.load_kwargs["device"] == device  # type: ignore[attr-defined]


def test_the_device_is_not_part_of_what_an_index_records() -> None:
    cpu, _ = make(device="cpu")
    other, _ = make(device="cuda")
    assert cpu.fingerprint == other.fingerprint  # an index built on one is valid on the other


def test_the_default_device_is_auto() -> None:
    from ragkit.config import AppConfig

    assert AppConfig().embedder.device == "auto"


# --- trust_remote_code ------------------------------------------------------------------------


def test_remote_code_needs_a_pinned_commit_hash() -> None:
    with pytest.raises(ValueError, match=r"trust_remote_code.*revision"):
        make(trust_remote_code=True)
    with pytest.raises(ValueError, match=r"revision.*40"):
        make(trust_remote_code=True, revision="main")


def test_remote_code_on_logs_a_warning_and_passes_the_flag(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="ragkit.embed.sentence_transformers"):
        _, stub = make(model="org/model", trust_remote_code=True, revision=HASH)
    assert any(
        "trust_remote_code" in r.message and "org/model" in r.message for r in caplog.records
    )
    seen = stub.load_kwargs  # type: ignore[attr-defined]
    assert seen["trust_remote_code"] is True
    assert seen["revision"] == HASH


def test_no_warning_when_remote_code_is_off(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="ragkit.embed.sentence_transformers"):
        make()
    assert not caplog.records


def test_a_model_known_to_need_remote_code_fails_clearly_without_the_flag() -> None:
    with pytest.raises(ValueError, match=r"nomic-ai/nomic-embed-text-v1\.5.*trust_remote_code"):
        make(model="nomic-ai/nomic-embed-text-v1.5", dim=8)


# --- encoding ---------------------------------------------------------------------------------


async def test_batches_are_sorted_by_length_and_results_keep_input_order() -> None:
    embedder, stub = make(batch_size=3, normalize=False)
    texts = ["a" * n for n in (50, 5, 20, 1, 40, 10, 30)]
    vectors = await embedder.embed_documents(texts)

    assert [len(batch) for batch in stub.calls] == [3, 3, 1]
    lengths = [len(t) for batch in stub.calls for t in batch]
    assert lengths == sorted(lengths)
    for row, text in zip(vectors, texts, strict=True):
        assert np.allclose(row, StubModel.raw_vector(text, 8))


async def test_vectors_are_unit_length_by_default() -> None:
    embedder, _ = make()
    vectors = await embedder.embed_documents(["one", "two words", "three words here"])
    assert vectors.shape == (3, 8)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


async def test_normalize_false_returns_the_raw_vectors() -> None:
    embedder, _ = make(normalize=False)
    (vector,) = await embedder.embed_documents(["hello world"])
    assert not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-3)


async def test_documents_get_the_document_prefix_and_queries_the_query_prefix() -> None:
    embedder, stub = make(query_prefix="query: ", document_prefix="passage: ", normalize=False)
    doc = (await embedder.embed_documents(["same text"]))[0]
    query = await embedder.embed_query("same text")
    assert stub.calls == [["passage: same text"], ["query: same text"]]
    assert not np.allclose(doc, query)
    assert query.shape == (8,)


async def test_no_prefix_means_the_text_is_sent_as_is() -> None:
    embedder, stub = make(query_prefix="", document_prefix="")
    await embedder.embed_documents(["x"])
    await embedder.embed_query("y")
    assert stub.calls == [["x"], ["y"]]


async def test_empty_batch_returns_an_empty_matrix_without_calling_the_model() -> None:
    embedder, stub = make()
    vectors = await embedder.embed_documents([])
    assert vectors.shape == (0, 8)
    assert stub.calls == []


async def test_inference_runs_off_the_event_loop_thread() -> None:
    embedder, stub = make()
    await embedder.embed_documents(["hello"])
    await embedder.embed_query("hello")
    assert stub.threads
    assert all(t != threading.get_ident() for t in stub.threads)


async def test_a_model_returning_the_wrong_shape_is_an_error() -> None:
    class Wrong(StubModel):
        def encode(self, sentences: Sequence[str], **kwargs: Any) -> np.ndarray:
            return np.zeros((len(sentences), self.dim + 1), dtype=np.float32)

    embedder, _ = make(Wrong())
    with pytest.raises(ValueError, match="shape"):
        await embedder.embed_documents(["x"])


# --- identity ---------------------------------------------------------------------------------


def test_fingerprint_and_ids_describe_the_embedder() -> None:
    embedder, _ = make(
        model="org/model", query_prefix="q: ", document_prefix="d: ", normalize=False, dim=8
    )
    assert embedder.model_id == "org/model"
    assert embedder.dim == 8
    assert embedder.fingerprint == EmbedderFingerprint("org/model", 8, "q: ", "d: ", False)


def test_registered_and_satisfies_the_embedder_port() -> None:
    assert "sentence-transformers" in registry.available("embedder")
    embedder, _ = make()
    assert isinstance(embedder, Embedder)


def test_registry_builds_it_with_config_style_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = StubModel(dim=384)
    monkeypatch.setattr(st_module, "_load_model", lambda **_: stub)
    made = registry.create(
        "embedder", {"type": "sentence-transformers", "model": "x/y", "dim": 384}
    )
    assert isinstance(made, SentenceTransformerEmbedder)
    assert made.dim == 384


# --- the real model (slow: downloads bge-small once into the Hugging Face cache) ---------------


@pytest.mark.slow
async def test_real_bge_small_embeds_with_the_configured_shape() -> None:
    embedder = SentenceTransformerEmbedder(
        model="BAAI/bge-small-en-v1.5",
        dim=384,
        max_seq_length=512,
        query_prefix=BGE_QUERY,
    )
    docs = await embedder.embed_documents(
        [
            "Sick leave over 2 days needs a medical certificate within 3 days.",
            "Quarterly revenue forecast for the cloud division.",
            "A doctor's note is required after two sick days.",
        ]
    )
    assert docs.shape == (3, 384)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)

    query = await embedder.embed_query("Do I need a medical certificate for sick leave?")
    assert query.shape == (384,)
    scores = docs @ query
    assert scores[0] > scores[1] and scores[2] > scores[1]
    unprefixed = (await embedder.embed_documents(["Do I need a medical certificate?"]))[0]
    assert not np.allclose(unprefixed, query)
