"""Tests for building embedders from configuration (global and per collection)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import ragkit.embed.sentence_transformers as st_module
from ragkit import registry
from ragkit.config import AppConfig
from ragkit.embed.cache import CachedEmbedder
from ragkit.embed.factory import build_embedder
from ragkit.embed.fake import FakeEmbedder
from ragkit.embed.sentence_transformers import SentenceTransformerEmbedder
from ragkit.ports import Embedder
from ragkit.stores.index_meta import EmbedderMismatchError, IndexMetaStore


def fake_cfg(tmp_path: Path | None = None, **extra: Any) -> AppConfig:
    cache = str(tmp_path / "emb.sqlite") if tmp_path else None
    return AppConfig(
        embedder={"type": "fake", "model": "fake", "dim": 16, "cache_path": cache},
        collections={
            "legal-docs": {
                "embedder": {"type": "fake", "model": "fake", "dim": 32, "cache_path": cache}
            }
        },
        **extra,
    )


def test_registered_embedders() -> None:
    assert {"fake", "sentence-transformers"} <= set(registry.available("embedder"))


def test_the_embedder_is_selected_from_config_by_name() -> None:
    embedder = build_embedder(fake_cfg())
    assert isinstance(embedder, FakeEmbedder)
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 16


def test_collections_use_their_own_embedder_or_the_global_one() -> None:
    cfg = fake_cfg()
    assert build_embedder(cfg, "legal-docs").dim == 32
    assert build_embedder(cfg, "docs").dim == 16
    assert build_embedder(cfg, None).dim == 16


async def test_a_cache_path_wraps_the_embedder_in_the_embedding_cache(tmp_path: Path) -> None:
    embedder = build_embedder(fake_cfg(tmp_path))
    assert isinstance(embedder, CachedEmbedder)
    first = await embedder.embed_documents(["hello", "world"])
    again = await embedder.embed_documents(["hello", "world"])
    assert np.array_equal(first, again)
    assert (embedder.hits, embedder.misses) == (2, 2)
    assert (tmp_path / "emb.sqlite").is_file()


def test_the_sentence_transformers_adapter_gets_exactly_the_per_model_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    class Stub:
        max_seq_length = 512

        def get_sentence_embedding_dimension(self) -> int:
            return 768

    def loader(**kwargs: Any) -> Stub:
        seen.update(kwargs)
        return Stub()

    monkeypatch.setattr(st_module, "_load_model", loader)
    cfg = AppConfig(embedder={"preset": "e5-base-v2", "cache_path": None, "device": "cpu"})
    embedder = build_embedder(cfg)
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert seen == {
        "model": "intfloat/e5-base-v2",
        "device": "cpu",
        "trust_remote_code": False,
        "revision": None,
    }
    assert embedder.fingerprint.query_prefix == "query: "
    assert embedder.fingerprint.document_prefix == "passage: "
    assert embedder.dim == 768


def test_each_collections_index_remembers_its_own_embedder() -> None:
    cfg = fake_cfg()
    store = IndexMetaStore()
    docs = build_embedder(cfg, "docs")
    legal = build_embedder(cfg, "legal-docs")
    store.bind(cfg.index_name("docs"), docs.fingerprint)
    store.bind(cfg.index_name("legal-docs"), legal.fingerprint)
    store.check(cfg.index_name("docs"), docs.fingerprint)
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        store.check(cfg.index_name("docs"), legal.fingerprint)
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        store.bind(cfg.index_name("legal-docs"), docs.fingerprint)


def test_changing_the_embedder_of_a_collection_is_caught_for_its_existing_index() -> None:
    store = IndexMetaStore()
    before = AppConfig(embedder={"type": "fake", "model": "fake", "dim": 16, "cache_path": None})
    store.bind(before.index_name(), build_embedder(before).fingerprint)
    after = AppConfig(embedder={"type": "fake", "model": "fake", "dim": 24, "cache_path": None})
    with pytest.raises(EmbedderMismatchError, match="re-index"):
        store.check(after.index_name(), build_embedder(after).fingerprint)
