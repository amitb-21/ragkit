"""Tests for the chunker settings in the configuration and their cross-checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.config import AppConfig, ConfigError, load_config

BASE_YAML = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for name in list(os.environ):
        if name.upper().startswith("RAG__"):
            monkeypatch.delenv(name, raising=False)


LONG_EMBEDDER = "embedder:\n  model: acme/long\n  dim: 384\n  max_seq_length: 1024\n"


def load_yaml(tmp_path: Path, text: str) -> AppConfig:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_base_yaml_has_the_new_chunker_and_embedder_settings() -> None:
    cfg = load_config(BASE_YAML)
    assert cfg.chunker.tokenizer == "BAAI/bge-small-en-v1.5"
    assert cfg.chunker.overlap == "last_block"
    assert cfg.chunker.overlap_tokens == 60
    assert cfg.chunker.merge_small == "siblings"
    assert cfg.chunker.keep_together == []
    assert cfg.chunker.keep_together_max_tokens is None
    assert cfg.embedder.max_seq_length == 512


def test_keep_together_max_tokens_defaults_to_the_embedder_limit_minus_64() -> None:
    spec = AppConfig().chunker_spec()
    assert spec["keep_together_max_tokens"] == 512 - 64
    assert spec["type"] == "structure-aware"
    assert spec["tokenizer"] == "BAAI/bge-small-en-v1.5"


def test_the_default_follows_the_embedder_max_sequence_length(tmp_path: Path) -> None:
    cfg = load_yaml(tmp_path, LONG_EMBEDDER)
    assert cfg.chunker_spec()["keep_together_max_tokens"] == 1024 - 64


def test_max_tokens_plus_64_must_fit_the_embedder_limit(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"chunker\.max_tokens \(460\).*64.*512"):
        load_yaml(tmp_path, "chunker:\n  max_tokens: 460\n")
    assert load_yaml(tmp_path, "chunker:\n  max_tokens: 448\n").chunker.max_tokens == 448


def test_a_longer_embedder_limit_allows_longer_chunks(tmp_path: Path) -> None:
    text = "chunker:\n  max_tokens: 900\n" + LONG_EMBEDDER
    assert load_yaml(tmp_path, text).chunker.max_tokens == 900


def test_explicit_keep_together_cap_must_fit_the_limit_and_cover_max_tokens(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigError, match=r"keep_together_max_tokens \(460\).*512"):
        load_yaml(tmp_path, "chunker:\n  keep_together_max_tokens: 460\n")
    with pytest.raises(ConfigError, match=r"keep_together_max_tokens.*max_tokens"):
        load_yaml(tmp_path, "chunker:\n  max_tokens: 300\n  keep_together_max_tokens: 200\n")
    cfg = load_yaml(tmp_path, "chunker:\n  keep_together_max_tokens: 448\n")
    assert cfg.chunker_spec()["keep_together_max_tokens"] == 448


def test_invalid_keep_together_regex_fails_at_load_time(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"keep_together.*Clause \(unclosed"):
        load_yaml(tmp_path, 'chunker:\n  keep_together: ["Clause (unclosed"]\n')


def test_valid_keep_together_patterns_are_kept(tmp_path: Path) -> None:
    cfg = load_yaml(tmp_path, 'chunker:\n  keep_together: ["Clause \\\\d+", "^Definition"]\n')
    assert cfg.chunker.keep_together == ["Clause \\d+", "^Definition"]


def test_overlap_must_be_a_known_mode_and_the_budget_non_negative(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"chunker\.overlap"):
        load_yaml(tmp_path, "chunker:\n  overlap: sentences\n")
    with pytest.raises(ConfigError, match=r"chunker\.overlap_tokens"):
        load_yaml(tmp_path, "chunker:\n  overlap_tokens: -1\n")
    assert load_yaml(tmp_path, "chunker:\n  overlap: none\n").chunker.overlap == "none"


def test_overlap_budget_must_be_smaller_than_max_tokens(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="overlap_tokens"):
        load_yaml(tmp_path, "chunker:\n  max_tokens: 50\n  min_tokens: 10\n  overlap_tokens: 50\n")


def test_max_seq_length_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"embedder\.max_seq_length"):
        load_yaml(tmp_path, "embedder:\n  max_seq_length: 0\n")


def test_merge_small_accepts_only_known_modes(tmp_path: Path) -> None:
    assert load_yaml(tmp_path, "chunker:\n  merge_small: any\n").chunker.merge_small == "any"
    with pytest.raises(ConfigError, match=r"chunker\.merge_small"):
        load_yaml(tmp_path, "chunker:\n  merge_small: everything\n")
    assert AppConfig().chunker_spec()["merge_small"] == "siblings"
