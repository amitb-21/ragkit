"""Secrets normally come from a gitignored ``.env`` file (design 7)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragkit.cli import app
from ragkit.config import ConfigError, load_config

SECRET = "sk-from-the-env-file"


@pytest.fixture(autouse=True)
def _no_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RAG__LLM__API_KEY", "RAG__LLM__MODEL", "RAG__VECTOR_STORE__DSN"):
        monkeypatch.delenv(name, raising=False)


def env_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_rag_entries_are_read_and_never_shown(tmp_path: Path) -> None:
    path = env_file(tmp_path, f"# secrets\nRAG__LLM__API_KEY={SECRET}\nHF_TOKEN=hf_x\n")
    cfg = load_config(env_file=path)
    assert cfg.llm.api_key is not None and cfg.llm.api_key.get_secret_value() == SECRET
    assert SECRET not in repr(cfg) + cfg.model_dump_json()
    assert cfg.config_hash() == load_config().config_hash()


def test_the_environment_beats_the_file_and_the_file_beats_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml = tmp_path / "c.yaml"
    yaml.write_text("llm: { model: from-yaml, timeout_s: 5 }\n", encoding="utf-8")
    path = env_file(tmp_path, "RAG__LLM__MODEL=from-file\n")
    cfg = load_config(yaml, env_file=path)
    assert (cfg.llm.model, cfg.llm.timeout_s) == ("from-file", 5)
    monkeypatch.setenv("RAG__LLM__MODEL", "from-env")
    assert load_config(yaml, env_file=path).llm.model == "from-env"


def test_empty_entries_and_a_missing_file_change_nothing(tmp_path: Path) -> None:
    path = env_file(tmp_path, "RAG__LLM__API_KEY=\nRAG__VECTOR_STORE__DSN=\n")
    cfg = load_config(env_file=path)
    assert cfg.llm.api_key is None and cfg.vector_store.dsn is None
    assert load_config(env_file=tmp_path / "nope").llm.api_key is None


def test_a_wrong_entry_is_reported_by_name_without_its_value(tmp_path: Path) -> None:
    path = env_file(tmp_path, f"RAG__LLM__API_KYE={SECRET}\n")
    with pytest.raises(ConfigError, match=r"llm\.api_kye") as caught:
        load_config(env_file=path)
    assert SECRET not in str(caught.value)


def test_the_cli_reads_dot_env_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file(tmp_path, "RAG__LLM__NOT_A_KEY=1\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAGKIT_ENV_FILE", raising=False)
    result = CliRunner().invoke(app, ["llm-ping"])
    assert result.exit_code == 1 and "llm.not_a_key" in result.output


def test_tests_never_read_the_real_dot_env() -> None:
    import os

    assert os.environ["RAGKIT_ENV_FILE"] == ""
