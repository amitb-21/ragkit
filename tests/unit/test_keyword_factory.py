"""Tests for the keyword-index settings in the configuration and the factory."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.config import AppConfig, ConfigError, load_config
from ragkit.ports import KeywordIndex
from ragkit.stores.factory import build_keyword_index
from ragkit.stores.keyword.bm25 import Bm25Index

BASE_YAML = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("RAG__"):
            monkeypatch.delenv(name, raising=False)


def load_yaml(tmp_path: Path, text: str) -> AppConfig:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_registered_under_bm25() -> None:
    assert "bm25" in registry.available("keyword_index")


def test_the_defaults_are_k1_0_9_and_b_0_4_in_the_code_and_in_base_yaml() -> None:
    cfg = AppConfig().keyword_index
    assert (cfg.type, cfg.k1, cfg.b) == ("bm25", 0.9, 0.4)
    loaded = load_config(BASE_YAML).keyword_index
    assert (loaded.type, loaded.k1, loaded.b) == ("bm25", 0.9, 0.4)
    assert "k1: 0.9" in BASE_YAML.read_text(encoding="utf-8")


def test_the_parameters_are_validated_at_load_time(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"keyword_index\.k1"):
        load_yaml(tmp_path, "keyword_index: { type: bm25, k1: -1 }\n")
    with pytest.raises(ConfigError, match=r"keyword_index\.b"):
        load_yaml(tmp_path, "keyword_index: { type: bm25, b: 1.5 }\n")
    assert (
        load_yaml(tmp_path, "keyword_index: { type: bm25, k1: 1.2, b: 0.75 }\n").keyword_index.k1
        == 1.2
    )


def test_the_index_is_built_from_config_by_name() -> None:
    index = build_keyword_index(AppConfig(keyword_index={"type": "bm25", "k1": 1.2, "b": 0.75}))
    assert isinstance(index, Bm25Index)
    assert isinstance(index, KeywordIndex)
    assert (index.k1, index.b) == (1.2, 0.75)


def test_an_unknown_type_lists_the_available_ones() -> None:
    with pytest.raises(ValueError, match=r"unknown keyword_index: 'nope'.*bm25"):
        build_keyword_index(AppConfig(keyword_index={"type": "nope"}))


def test_an_explicit_setting_the_adapter_does_not_take_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    @registry.register("keyword_index", "no-settings")
    class NoSettings(Bm25Index):
        def __init__(self) -> None:
            super().__init__()

    with pytest.raises(ValueError, match=r"keyword_index\.k1.*'no-settings'.*does not take"):
        build_keyword_index(AppConfig(keyword_index={"type": "no-settings", "k1": 1.0}))
    assert isinstance(
        build_keyword_index(AppConfig(keyword_index={"type": "no-settings"})), NoSettings
    )
