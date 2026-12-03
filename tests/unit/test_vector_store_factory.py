"""Tests for building the vector store from configuration, and the new config fields."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragkit import registry
from ragkit.config import AppConfig, ConfigError, load_config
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


def test_a_memory_store_config_that_sets_a_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"vector_store\.path.*memory.*nothing on disk"):
        AppConfig(vector_store={"type": "memory", "path": str(tmp_path / "x")})
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text("vector_store: { type: memory, path: somewhere }\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"vector_store.*path.*memory"):
        load_config(config_file)


def test_a_memory_store_without_a_path_stays_in_memory_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = build_vector_store(AppConfig(vector_store={"type": "memory"}))
    assert isinstance(store, MemoryVectorStore)
    assert list(tmp_path.iterdir()) == []  # not even the default data/indexes


def test_the_default_path_does_not_count_as_set() -> None:
    assert AppConfig().vector_store.type == "faiss"
    assert AppConfig(vector_store={"type": "memory"}).vector_store.type == "memory"


def test_switching_to_memory_by_environment_is_refused_while_the_yaml_sets_a_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG__VECTOR_STORE__TYPE", "memory")
    with pytest.raises(ConfigError, match=r"remove path"):
        load_config(BASE_YAML)  # base.yaml names data/indexes explicitly


def test_the_factory_rejects_explicit_settings_the_chosen_adapter_does_not_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    @registry.register("vector_store", "no-settings")
    class NoSettings(MemoryVectorStore):
        def __init__(self) -> None:
            super().__init__()

    with pytest.raises(ValueError, match=r"vector_store\.path.*'no-settings'.*does not take"):
        build_vector_store(AppConfig(vector_store={"type": "no-settings", "path": "x"}))
    assert isinstance(
        build_vector_store(AppConfig(vector_store={"type": "no-settings"})), NoSettings
    )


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
