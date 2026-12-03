"""Tests for per-model embedder settings, presets and per-collection overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from ragkit.config import AppConfig, ConfigError, load_config
from ragkit.embed.presets import PRESETS

BASE_YAML = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
BGE_QUERY = "Represent this sentence for searching relevant passages: "
HASH = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("RAG__"):
            monkeypatch.delenv(name, raising=False)


def load_yaml(tmp_path: Path, text: str) -> AppConfig:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def cfg(**embedder: Any) -> AppConfig:
    return AppConfig(embedder=embedder)


# --- presets ----------------------------------------------------------------------------------


def test_the_known_presets() -> None:
    assert sorted(PRESETS) == [
        "bge-base-en-v1.5",
        "bge-small-en-v1.5",
        "e5-base-v2",
        "e5-small-v2",
        "nomic-embed-text-v1.5",
    ]


@pytest.mark.parametrize(
    ("preset", "model", "dim", "max_len", "query_prefix", "document_prefix"),
    [
        ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", 384, 512, BGE_QUERY, ""),
        ("bge-base-en-v1.5", "BAAI/bge-base-en-v1.5", 768, 512, BGE_QUERY, ""),
        ("e5-small-v2", "intfloat/e5-small-v2", 384, 512, "query: ", "passage: "),
        ("e5-base-v2", "intfloat/e5-base-v2", 768, 512, "query: ", "passage: "),
    ],
)
def test_a_preset_fills_every_per_model_setting(
    preset: str, model: str, dim: int, max_len: int, query_prefix: str, document_prefix: str
) -> None:
    e = cfg(preset=preset).embedder
    assert (e.model, e.dim, e.max_seq_length) == (model, dim, max_len)
    assert (e.query_prefix, e.document_prefix) == (query_prefix, document_prefix)
    assert e.normalize is True
    assert e.trust_remote_code is False
    assert e.revision is None


def test_the_default_embedder_is_the_bge_small_preset() -> None:
    assert AppConfig().embedder == cfg(preset="bge-small-en-v1.5").embedder


def test_any_field_overrides_the_preset() -> None:
    e = cfg(preset="e5-small-v2", normalize=False, batch_size=8, query_prefix="q> ").embedder
    assert e.model == "intfloat/e5-small-v2"
    assert e.document_prefix == "passage: "
    assert (e.normalize, e.batch_size, e.query_prefix) == (False, 8, "q> ")


def test_an_unknown_preset_lists_the_available_ones(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"unknown preset 'nope'.*bge-small-en-v1\.5.*e5-base-v2"):
        load_yaml(tmp_path, "embedder:\n  preset: nope\n")


def test_switching_models_is_one_line_in_yaml_or_in_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert load_yaml(tmp_path, "embedder:\n  preset: e5-base-v2\n").embedder.dim == 768
    monkeypatch.setenv("RAG__EMBEDDER__PRESET", "e5-small-v2")
    e = load_config(BASE_YAML).embedder  # base.yaml names the bge-small preset
    assert (e.model, e.query_prefix) == ("intfloat/e5-small-v2", "query: ")


def test_a_known_model_name_without_a_preset_gets_that_models_settings() -> None:
    e = cfg(model="intfloat/e5-base-v2").embedder
    assert (e.dim, e.query_prefix, e.document_prefix) == (768, "query: ", "passage: ")


def test_a_custom_model_gets_neutral_defaults_but_must_state_its_dimension() -> None:
    e = cfg(model="acme/custom-embedder", dim=256).embedder
    assert (e.query_prefix, e.document_prefix, e.normalize, e.max_seq_length) == ("", "", True, 512)
    with pytest.raises(ValueError, match=r"embedder\.dim.*acme/custom-embedder"):
        cfg(model="acme/custom-embedder")


# --- checks against what is known about a model ---------------------------------------------


def test_dim_must_match_a_known_model_at_load_time(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"embedder\.dim \(768\).*BAAI/bge-small-en-v1\.5.*384"):
        load_yaml(tmp_path, "embedder:\n  preset: bge-small-en-v1.5\n  dim: 768\n")


def test_max_seq_length_must_match_a_known_model_at_load_time(tmp_path: Path) -> None:
    text = "embedder:\n  preset: bge-small-en-v1.5\n  max_seq_length: 256\n"
    with pytest.raises(ConfigError, match=r"embedder\.max_seq_length \(256\).*512"):
        load_yaml(tmp_path, text)


def test_the_fake_embedder_skips_the_model_checks() -> None:
    e = cfg(type="fake", model="fake", dim=16).embedder
    assert (e.type, e.dim) == ("fake", 16)
    assert cfg(type="fake", dim=16).embedder.dim == 16  # not checked against bge-small


# --- trust_remote_code and pinned revisions ---------------------------------------------------


def test_nomic_does_not_enable_remote_code_by_itself_and_fails_clearly() -> None:
    with pytest.raises(ValueError) as exc:
        cfg(preset="nomic-embed-text-v1.5")
    message = str(exc.value)
    assert "nomic-ai/nomic-embed-text-v1.5" in message
    assert "trust_remote_code: true" in message
    assert "revision" in message


def test_remote_code_needs_a_full_commit_hash_revision() -> None:
    with pytest.raises(ValueError, match=r"trust_remote_code.*embedder\.revision"):
        cfg(preset="nomic-embed-text-v1.5", trust_remote_code=True)
    with pytest.raises(ValueError, match=r"revision.*40"):
        cfg(preset="nomic-embed-text-v1.5", trust_remote_code=True, revision="main")
    with pytest.raises(ValueError, match=r"revision.*40"):
        cfg(preset="nomic-embed-text-v1.5", trust_remote_code=True, revision="abc123")


def test_nomic_works_once_remote_code_is_enabled_with_a_pinned_revision() -> None:
    e = cfg(preset="nomic-embed-text-v1.5", trust_remote_code=True, revision=HASH).embedder
    assert e.model == "nomic-ai/nomic-embed-text-v1.5"
    assert (e.dim, e.max_seq_length) == (768, 8192)
    assert (e.query_prefix, e.document_prefix) == ("search_query: ", "search_document: ")
    assert e.trust_remote_code is True
    assert e.revision == HASH


def test_remote_code_on_any_model_needs_the_pin() -> None:
    with pytest.raises(ValueError, match="revision"):
        cfg(model="acme/custom", dim=8, trust_remote_code=True)
    e = cfg(model="acme/custom", dim=8, trust_remote_code=True, revision=HASH).embedder
    assert e.trust_remote_code is True


def test_a_revision_without_remote_code_may_be_any_tag_or_branch() -> None:
    assert cfg(preset="bge-small-en-v1.5", revision="v1.5").embedder.revision == "v1.5"


# --- per-collection overrides -----------------------------------------------------------------

LEGAL = "collections:\n  legal-docs:\n    embedder: { preset: bge-base-en-v1.5 }\n"


def test_a_collection_can_override_the_global_embedder(tmp_path: Path) -> None:
    c = load_yaml(tmp_path, LEGAL)
    assert c.embedder_for("legal-docs").dim == 768
    assert c.embedder_for("legal-docs").model == "BAAI/bge-base-en-v1.5"


def test_other_collections_fall_back_to_the_global_embedder(tmp_path: Path) -> None:
    c = load_yaml(tmp_path, LEGAL)
    assert c.embedder_for("docs") == c.embedder
    assert c.embedder_for(None) == c.embedder
    assert AppConfig().embedder_for("anything") == AppConfig().embedder


def test_a_collection_override_replaces_the_embedder_section_wholesale(tmp_path: Path) -> None:
    text = (
        "embedder:\n  preset: e5-small-v2\n  batch_size: 8\n"
        "collections:\n  c:\n    embedder: { model: acme/m, dim: 32 }\n"
    )
    e = load_yaml(tmp_path, text).embedder_for("c")
    assert (e.model, e.dim, e.query_prefix, e.batch_size) == ("acme/m", 32, "", 64)


def test_collection_settings_are_validated(tmp_path: Path) -> None:
    with pytest.raises(
        ConfigError, match=r"collections\.legal-docs\.embedder: embedder\.dim \(10\)"
    ):
        load_yaml(
            tmp_path,
            "collections:\n  legal-docs:\n    embedder: { preset: bge-base-en-v1.5, dim: 10 }\n",
        )
    with pytest.raises(ConfigError, match=r"collections\.x\.bogus.*unknown key"):
        load_yaml(tmp_path, "collections:\n  x:\n    bogus: 1\n")


def test_chunks_must_fit_every_collections_embedder(tmp_path: Path) -> None:
    text = "collections:\n  short:\n    embedder: { model: acme/m, dim: 32, max_seq_length: 256 }\n"
    with pytest.raises(ConfigError, match=r"collections\.short.*max_tokens \(400\).*256"):
        load_yaml(tmp_path, text)


def test_the_keep_together_default_follows_the_collections_embedder(tmp_path: Path) -> None:
    text = "collections:\n  long:\n    embedder: { model: acme/m, dim: 32, max_seq_length: 1024 }\n"
    c = load_yaml(tmp_path, text)
    assert c.chunker_spec()["keep_together_max_tokens"] == 512 - 64
    assert c.chunker_spec("long")["keep_together_max_tokens"] == 1024 - 64
    assert c.chunker_spec("other")["keep_together_max_tokens"] == 512 - 64


def test_secrets_in_a_collection_override_are_rejected_in_yaml(tmp_path: Path) -> None:
    text = "collections:\n  x:\n    embedder: { api_key: sk-123 }\n"
    with pytest.raises(ConfigError, match=r"collections\.x\.embedder\.api_key.*environment"):
        load_yaml(tmp_path, text)
    with pytest.raises(ConfigError, match=r"embedder\.api_key.*environment"):
        load_yaml(tmp_path, "embedder:\n  api_key: sk-123\n")


def test_index_names_combine_collection_and_index_version(tmp_path: Path) -> None:
    c = load_yaml(tmp_path, "collection: handbook\nindex_version: v3\n")
    assert c.index_name() == "handbook@v3"
    assert c.index_name("legal-docs") == "legal-docs@v3"


def test_collection_overrides_change_the_config_hash(tmp_path: Path) -> None:
    assert load_yaml(tmp_path, LEGAL).config_hash() != AppConfig().config_hash()


def test_base_yaml_names_the_preset_and_matches_the_defaults() -> None:
    text = BASE_YAML.read_text(encoding="utf-8")
    assert "preset: bge-small-en-v1.5" in text
    assert load_config(BASE_YAML).config_hash() == AppConfig().config_hash()
