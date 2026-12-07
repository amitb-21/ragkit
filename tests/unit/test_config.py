"""Tests for typed configuration loading, env overrides, validation and hashing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from ragkit.config import AppConfig, ConfigError, load_config

BASE_YAML = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for name in list(os.environ):
        if name.upper().startswith("RAG__"):
            monkeypatch.delenv(name, raising=False)


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# --- loading ---------------------------------------------------------------------------------


def test_base_yaml_loads_into_typed_objects() -> None:
    cfg = load_config(BASE_YAML)
    assert isinstance(cfg, AppConfig)
    assert cfg.collection == "docs"
    assert cfg.chunker.type == "structure-aware"
    assert isinstance(cfg.chunker.max_tokens, int)
    assert cfg.chunker.max_tokens == 400
    assert cfg.retrieval.fusion.k == 60
    assert cfg.retrieval.candidates == 40
    assert cfg.retrieval.query_transform is None
    assert cfg.generation.abstain_threshold is None  # set with a reranker, see configs/gpu.yaml
    assert cfg.generation.max_chunks_per_doc == 2
    assert [loader.type for loader in cfg.loaders] == ["markdown", "html", "pdf"]
    assert cfg.keyword_index.type == "bm25"


def test_defaults_match_base_yaml() -> None:
    assert AppConfig().config_hash() == load_config(BASE_YAML).config_hash()


def test_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_empty_yaml_gives_defaults(tmp_path: Path) -> None:
    assert load_config(write_yaml(tmp_path, "")).config_hash() == AppConfig().config_hash()


def test_yaml_must_be_a_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write_yaml(tmp_path, "- a\n- b\n"))


# --- environment overrides -------------------------------------------------------------------


def test_env_overrides_nested_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__LLM__MODEL", "x")
    assert load_config(BASE_YAML).llm.model == "x"


def test_env_beats_yaml_and_is_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_yaml(tmp_path, "retrieval:\n  candidates: 7\n")
    assert load_config(path).retrieval.candidates == 7
    monkeypatch.setenv("RAG__RETRIEVAL__CANDIDATES", "11")
    cfg = load_config(path)
    assert cfg.retrieval.candidates == 11
    assert isinstance(cfg.retrieval.candidates, int)


def test_env_override_keeps_sibling_yaml_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_yaml(tmp_path, "llm:\n  model: from-yaml\n  timeout_s: 5\n")
    monkeypatch.setenv("RAG__LLM__MODEL", "from-env")
    cfg = load_config(path)
    assert cfg.llm.model == "from-env"
    assert cfg.llm.timeout_s == 5


# --- validation ------------------------------------------------------------------------------


def test_unknown_top_level_key_fails_with_its_name(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"retreival.*unknown key"):
        load_config(write_yaml(tmp_path, "retreival:\n  candidates: 3\n"))


def test_unknown_nested_key_fails_with_dotted_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"retrieval\.candidatez.*unknown key"):
        load_config(write_yaml(tmp_path, "retrieval:\n  candidatez: 3\n"))


def test_wrong_type_fails_with_dotted_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"retrieval\.candidates"):
        load_config(write_yaml(tmp_path, "retrieval:\n  candidates: many\n"))


def test_invalid_env_value_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__RETRIEVAL__CANDIDATES", "lots")
    with pytest.raises(ConfigError, match=r"retrieval\.candidates"):
        load_config(BASE_YAML)


def test_cross_field_rule_min_tokens_not_above_max(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="min_tokens"):
        load_config(write_yaml(tmp_path, "chunker:\n  max_tokens: 50\n  min_tokens: 100\n"))


def test_all_problems_are_reported_together(tmp_path: Path) -> None:
    text = "retrieval:\n  candidatez: 3\n  per_source_k: lots\n"
    with pytest.raises(ConfigError) as exc:
        load_config(write_yaml(tmp_path, text))
    assert "candidatez" in str(exc.value)
    assert "per_source_k" in str(exc.value)


# --- secrets ---------------------------------------------------------------------------------


def test_secrets_in_yaml_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"llm\.api_key.*environment"):
        load_config(write_yaml(tmp_path, "llm:\n  api_key: sk-123\n"))


def test_nested_secret_in_yaml_is_rejected(tmp_path: Path) -> None:
    text = "eval:\n  judge:\n    llm:\n      api_key: sk-123\n"
    with pytest.raises(ConfigError, match=r"eval\.judge\.llm\.api_key"):
        load_config(write_yaml(tmp_path, text))


def test_secrets_come_from_env_and_never_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__LLM__API_KEY", "sk-super-secret")
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", f"postgresql://u:{'pw-secret'}@h/db")
    cfg = load_config(BASE_YAML)
    assert cfg.llm.api_key is not None
    assert cfg.llm.api_key.get_secret_value() == "sk-super-secret"
    for text in (repr(cfg), str(cfg), cfg.model_dump_json(), str(cfg.model_dump())):
        assert "sk-super-secret" not in text
        assert "pw-secret" not in text


# --- hashing ---------------------------------------------------------------------------------


def test_hash_is_hex_and_identical_for_equal_configs() -> None:
    first = load_config(BASE_YAML).config_hash()
    second = load_config(BASE_YAML).config_hash()
    assert first == second
    assert re.fullmatch(r"[0-9a-f]{64}", first)


def test_hash_ignores_key_order_in_yaml(tmp_path: Path) -> None:
    a = load_config(write_yaml(tmp_path, "collection: c\nindex_version: v9\n"))
    b = load_config(write_yaml(tmp_path, "index_version: v9\ncollection: c\n"))
    assert a.config_hash() == b.config_hash()


def _leaf_paths(data: Any, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    if isinstance(data, dict):
        paths: list[tuple[str, ...]] = []
        for key, value in data.items():
            paths.extend(_leaf_paths(value, (*prefix, key)))
        return paths
    return [prefix]


def _mutate(value: Any, path: tuple[str, ...]) -> Any:
    if path == ("collections",):
        return {"x": {"embedder": {"type": "fake", "model": "fake", "dim": 8}}}
    if path[-1] == "max_tokens_param":
        return "max_tokens" if value != "max_tokens" else "max_completion_tokens"
    if path == ("keyword_index", "analyzer"):
        return "english" if value != "english" else "plain"  # only these two exist
    if path == ("retrieval", "sources"):
        return ["bm25"]  # only "bm25" and "dense" exist
    if path == ("eval", "split"):
        return "test" if value != "test" else "dev"
    if path == ("conversation", "condense_when"):
        return "always" if value != "always" else "auto"
    if path == ("chunker", "overlap"):
        return "none" if value != "none" else "last_block"
    if path == ("chunker", "merge_small"):
        return "any" if value != "any" else "siblings"
    if path == ("chunker", "keep_together"):
        return ["Clause"]
    if path == ("chunker", "keep_together_max_tokens"):
        return 448
    if path == ("generation", "max_chunks_per_doc"):
        return 3  # the default is 2: another number is a change
    if path == ("verifier", "policy"):
        return "remove"
    if path == ("verifier", "llm"):
        return {"model": "another-model"}  # off (None) by default
    if path == ("verifier", "nli_threshold"):
        return 0.75
    if path == ("generation", "abstain_threshold"):
        return 0.5  # off (None) by default: a number is a change
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 0.05
    if isinstance(value, str):
        return value + "x"
    if value is None:
        return "hyde"
    if isinstance(value, list):
        return [*value, {"type": "extra"}]
    raise AssertionError(f"no mutation for {path!r}: {value!r}")


def test_hash_changes_when_any_value_changes() -> None:
    base = AppConfig()
    dumped = base.model_dump(mode="json")
    paths = _leaf_paths(dumped)
    assert len(paths) > 20  # the walk really covers the whole tree
    for path in paths:
        changed = base.model_dump(mode="json")
        node = changed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = _mutate(node[path[-1]], path)
        if path in {("embedder", "dim"), ("embedder", "max_seq_length")}:
            changed["embedder"]["model"] = "acme/custom"  # no longer a known model
        if path == ("embedder", "trust_remote_code"):
            changed["embedder"]["revision"] = "0" * 40
        assert AppConfig(**changed).config_hash() != base.config_hash(), path


def test_secrets_are_excluded_from_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    before = load_config(BASE_YAML).config_hash()
    monkeypatch.setenv("RAG__LLM__API_KEY", "sk-aaa")
    monkeypatch.setenv("RAG__EMBEDDER__API_KEY", "sk-bbb")
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", f"postgresql://u:{'p'}@h/db")
    monkeypatch.setenv("RAG__CACHE__URL", "redis://:pw@h:6379/0")
    assert load_config(BASE_YAML).config_hash() == before
    monkeypatch.setenv("RAG__LLM__API_KEY", "sk-different")
    assert load_config(BASE_YAML).config_hash() == before


# --- step 4.2: the shipped configurations ------------------------------------------------------

BENCH = Path(__file__).resolve().parents[2] / "configs" / "bench"
GPU_YAML = Path(__file__).resolve().parents[2] / "configs" / "gpu.yaml"


def test_the_gpu_configuration_adds_the_reranker_to_the_base_and_nothing_else_unasked() -> None:
    base, gpu = load_config(BASE_YAML), load_config(GPU_YAML)
    assert base.reranker.type == "none" and base.generation.abstain_threshold is None
    assert gpu.reranker.type == "cross-encoder"
    assert (gpu.reranker.model, gpu.reranker.dtype, gpu.reranker.device) == (
        "BAAI/bge-reranker-v2-m3",
        "float16",
        "cuda",
    )
    assert gpu.generation.abstain_threshold is not None  # calibrated on dev (step 4.2)
    assert gpu.generation.max_chunks_per_doc == 2
    assert (gpu.retrieval, gpu.chunker, gpu.llm) == (base.retrieval, base.chunker, base.llm)


@pytest.mark.parametrize(
    "name", ["mh-b2-hybrid.yaml", "mtrag-b2-hybrid.yaml", "mtrag-b2-hybrid-norewrite.yaml"]
)
def test_the_recorded_baselines_keep_the_context_they_were_measured_with(name: str) -> None:
    # These ran before the cap became the default; their rows must stay reproducible.
    assert load_config(BENCH / name).generation.max_chunks_per_doc is None


def test_the_benchmark_configs_that_test_the_cap_and_the_reranker_say_so() -> None:
    assert load_config(BENCH / "mh-b2-cap2.yaml").generation.max_chunks_per_doc == 2
    capped = load_config(BENCH / "mh-b3-bge-m3-cap2.yaml")
    assert capped.generation.max_chunks_per_doc == 2
    assert capped.reranker.model == "BAAI/bge-reranker-v2-m3"
