"""Tests for building the vector store from configuration, and the new config fields."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragkit import registry
from ragkit.config import AppConfig, load_config
from ragkit.embed.factory import build_embedder
from ragkit.models import Chunk
from ragkit.ports import VectorStore
from ragkit.stores.factory import build_vector_store
from ragkit.stores.vector.faiss_store import FaissVectorStore
from ragkit.stores.vector.memory_store import MemoryVectorStore

BASE_YAML = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"


def test_the_stores_are_registered() -> None:
    assert {"faiss", "memory"} <= set(registry.available("vector_store"))


def test_the_default_config_is_faiss_under_data_indexes() -> None:
    cfg = AppConfig()
    assert cfg.vector_store.type == "faiss"
    assert cfg.vector_store.path == "data/indexes"
    assert load_config(BASE_YAML).vector_store.path == "data/indexes"


def test_the_store_is_selected_from_config_by_name(tmp_path: Path) -> None:
    faiss_cfg = AppConfig(vector_store={"type": "faiss", "path": str(tmp_path / "idx")})
    store = build_vector_store(faiss_cfg)
    assert isinstance(store, FaissVectorStore)
    assert isinstance(store, VectorStore)
    assert (tmp_path / "idx").is_dir()
    assert isinstance(
        build_vector_store(AppConfig(vector_store={"type": "memory"})), MemoryVectorStore
    )


def test_an_unknown_store_type_lists_the_available_ones() -> None:
    cfg = AppConfig(vector_store={"type": "nope"})
    with pytest.raises(ValueError, match=r"unknown vector_store: 'nope'.*faiss.*memory"):
        build_vector_store(cfg)


def test_the_memory_store_does_not_write_to_the_configured_path(tmp_path: Path) -> None:
    cfg = AppConfig(vector_store={"type": "memory", "path": str(tmp_path / "never")})
    build_vector_store(cfg)
    assert not (tmp_path / "never").exists()


def test_the_embedder_config_has_a_fingerprint_matching_the_built_embedder() -> None:
    cfg = AppConfig(embedder={"type": "fake", "model": "fake", "dim": 16, "cache_path": None})
    assert cfg.embedder.fingerprint.model_id == "fake"
    assert cfg.embedder.fingerprint.dim == 16
    default = AppConfig().embedder.fingerprint
    assert default.model_id == "BAAI/bge-small-en-v1.5"
    assert default.query_prefix.startswith("Represent this sentence")
    assert default.document_prefix == ""
    assert default.normalize is True


async def test_an_end_to_end_add_binds_the_embedder_from_the_config(tmp_path: Path) -> None:
    cfg = AppConfig(
        embedder={"type": "fake", "model": "fake", "dim": 16, "cache_path": None},
        collections={
            "legal-docs": {
                "embedder": {"type": "fake", "model": "fake", "dim": 32, "cache_path": None}
            }
        },
        vector_store={"type": "faiss", "path": str(tmp_path / "idx")},
    )
    store = build_vector_store(cfg)
    for collection in ("docs", "legal-docs"):
        embedder = build_embedder(cfg, collection)
        texts = ["sick leave policy", "annual leave"]
        vectors = await embedder.embed_documents(texts)
        chunks = [Chunk(f"{collection}{i}", "d", t, t, 0, 1, (), {}) for i, t in enumerate(texts)]
        await store.upsert(
            cfg.index_name(collection), chunks, vectors, embedder=embedder.fingerprint
        )
    query = await build_embedder(cfg, "docs").embed_query("sick leave")
    results = await store.search(cfg.index_name("docs"), query, 5)
    assert {r.chunk.chunk_id for r in results} == {"docs0", "docs1"}
    assert np.isfinite([r.score for r in results]).all()
