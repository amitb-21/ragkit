"""The compose stack and its files (plan step 5.3, design 21). Docker is not needed here: the
files are read, and the stack itself is run by the step's Verify commands."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from ragkit.config import load_config

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"


def compose() -> dict[str, Any]:
    loaded = yaml.safe_load((DEPLOY / "compose.yaml").read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def services() -> dict[str, Any]:
    found: dict[str, Any] = compose()["services"]
    return found


def test_the_stack_has_the_planned_services_and_ollama_only_in_its_profile() -> None:
    assert {"api", "worker", "db", "redis", "migrate", "ollama"} <= set(services())
    for name, service in services().items():
        expected = ["local-llm"] if name.startswith("ollama") else None
        assert service.get("profiles") == expected, name


def test_only_the_api_is_published_and_only_to_this_machine() -> None:
    published = {n: s["ports"] for n, s in services().items() if "ports" in s}
    assert list(published) == ["api"]
    assert all(str(port).startswith("127.0.0.1:") for port in published["api"])


def test_the_database_password_comes_from_the_environment() -> None:
    password = services()["db"]["environment"]["POSTGRES_PASSWORD"]
    assert password.startswith("${POSTGRES_PASSWORD:?")  # compose refuses to start without it
    for name in ("api", "worker", "migrate"):
        assert "${POSTGRES_PASSWORD" in services()[name]["environment"]["RAG__VECTOR_STORE__DSN"]


def test_health_checks_and_start_order() -> None:
    all_services = services()
    for name in ("api", "db", "redis", "ollama"):
        assert "healthcheck" in all_services[name], name
    assert "/readyz" in str(all_services["api"]["healthcheck"]["test"])
    healthy, done = "service_healthy", "service_completed_successfully"
    assert all_services["migrate"]["depends_on"]["db"]["condition"] == healthy
    for name in ("api", "worker"):
        assert all_services[name]["depends_on"]["migrate"]["condition"] == done
    assert all_services["api"]["depends_on"]["ollama-pull"] == {
        "condition": done,
        "required": False,  # absent without the profile
    }


def test_the_worker_ingests_the_documents_folder_once() -> None:
    worker = services()["worker"]
    assert worker["command"][:3] == ["ragkit", "ingest", "/docs"]
    assert any(str(v).endswith(":/docs:ro") for v in worker["volumes"])
    assert "restart" not in worker  # it exits when done; run it again to pick up changes
    assert list((DEPLOY / "sample-docs").glob("*.md"))  # so that a fresh clone can answer


@pytest.mark.parametrize("name", ["openai.yaml", "local-llm.yaml"])
def test_the_deployment_configurations_load_and_use_postgres(name: str) -> None:
    config = load_config(DEPLOY / "config" / name)
    assert config.vector_store.type == "pgvector"
    if name == "local-llm.yaml":
        assert config.llm.base_url == "http://ollama:11434/v1"
        assert not config.llm.use_api_key  # a key in the environment is not sent to it


def test_the_image_is_built_from_the_lock_file_and_does_not_run_as_root() -> None:
    dockerfile = (DEPLOY / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    assert "--frozen" in dockerfile and "--no-editable" in dockerfile
    assert "\nUSER rag" in dockerfile


def test_secrets_and_data_never_reach_the_image() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for pattern in ("**/.env", "**/.env.*", "data", ".git", ".venv"):
        assert pattern in ignored, pattern


# --- deploy/init_env.py --------------------------------------------------------------------------


def run_init(env_file: Path, *options: str) -> str:
    done = subprocess.run(
        [sys.executable, str(DEPLOY / "init_env.py"), "--env-file", str(env_file), *options],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def settings(env_file: Path) -> dict[str, str]:
    lines = env_file.read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def test_init_env_makes_a_password_once_and_never_prints_it(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    printed = run_init(env_file)
    first = settings(env_file)["POSTGRES_PASSWORD"]
    assert len(first) >= 24 and first.replace("-", "").replace("_", "").isalnum()  # safe in a URL
    assert first not in printed
    run_init(env_file)
    assert settings(env_file)["POSTGRES_PASSWORD"] == first
    run_init(tmp_path / "other")
    assert settings(tmp_path / "other")["POSTGRES_PASSWORD"] != first


def test_init_env_keeps_what_is_there_and_can_choose_the_local_model(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("RAG__LLM__API_KEY=made-up", encoding="utf-8")  # no final newline
    run_init(env_file, "--local-llm")
    found = settings(env_file)
    assert found["RAG__LLM__API_KEY"] == "made-up"
    assert found["COMPOSE_PROFILES"] == "local-llm"
    assert found["RAGKIT_CONFIG"] == "/app/deploy/config/local-llm.yaml"
    assert "POSTGRES_PASSWORD" in found
