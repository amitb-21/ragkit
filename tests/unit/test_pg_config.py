"""Choosing the PostgreSQL store from configuration; no server is contacted (step 5.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.config import AppConfig, load_config
from ragkit.stores.factory import build_manifest, build_vector_store, ingest_lock

ROOT = Path(__file__).resolve().parents[2]


def test_the_base_configuration_can_be_switched_to_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """base.yaml names the default path, which a database store does not use."""
    monkeypatch.setenv("RAG__VECTOR_STORE__TYPE", "pgvector")
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", "postgresql://u:p@127.0.0.1:1/none")
    config = load_config(ROOT / "configs" / "base.yaml")
    with pytest.raises(ValueError, match="cannot connect") as refused:  # got as far as connecting
        build_vector_store(config)
    assert "u:p@" not in str(refused.value)


def test_a_path_of_your_own_is_refused_not_ignored() -> None:
    config = AppConfig(
        vector_store={"type": "pgvector", "path": "elsewhere", "dsn": "postgresql://x@h/db"}
    )
    with pytest.raises(ValueError, match=r"vector_store\.path.*does not take"):
        build_vector_store(config)


@pytest.mark.parametrize("build", [build_vector_store, build_manifest, ingest_lock])
def test_postgres_without_a_connection_string_says_where_to_put_it(build: object) -> None:
    config = AppConfig(vector_store={"type": "pgvector"})
    with pytest.raises(ValueError, match="RAG__VECTOR_STORE__DSN"):
        build(config)  # type: ignore[operator]


def test_the_connection_string_is_never_dumped_or_hashed() -> None:
    with_password = AppConfig(
        vector_store={"type": "pgvector", "dsn": "postgresql://u:hunter2@db/x"}
    )
    assert "hunter2" not in str(with_password.model_dump()) + repr(with_password)
    assert with_password.config_hash() == AppConfig(vector_store={"type": "pgvector"}).config_hash()
