"""Choosing the PostgreSQL store from configuration; no server is contacted (step 5.2)."""

from __future__ import annotations

from pathlib import Path

import psycopg
import pytest

from ragkit.config import AppConfig, load_config
from ragkit.stores.factory import build_manifest, build_vector_store, ingest_lock

ROOT = Path(__file__).resolve().parents[2]


def test_the_base_configuration_can_be_switched_to_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """base.yaml names the default path, which a database store does not use."""
    monkeypatch.setenv("RAG__VECTOR_STORE__TYPE", "pgvector")
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", "postgresql://u:p@db.invalid/none")

    def refuse(*args: object, **kwargs: object) -> None:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", refuse)  # no server is contacted
    config = load_config(ROOT / "configs" / "base.yaml")
    with pytest.raises(ValueError, match="cannot connect") as refused:  # got as far as connecting
        build_vector_store(config)
    assert "u:p@" not in str(refused.value)


@pytest.mark.parametrize(
    "dsn",
    ["postgresq://u:hunter2@db/x", "postgresql://u:hunter2%zz@db/x", "host=db password hunter2"],
)
def test_a_mistyped_connection_string_is_not_repeated(dsn: str) -> None:
    config = AppConfig(vector_store={"type": "pgvector", "dsn": dsn})
    with pytest.raises(ValueError, match="RAG__VECTOR_STORE__DSN") as refused:
        build_vector_store(config)
    assert "hunter2" not in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__suppress_context__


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


def test_a_connection_string_in_the_environment_does_not_bother_other_stores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """It lives in .env, where every command finds it, whichever store the config names."""
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", "postgresql://u:p@127.0.0.1:1/none")
    path = tmp_path / "faiss.yaml"
    index = (tmp_path / "index").as_posix()
    path.write_text(f"vector_store: {{ type: faiss, path: '{index}' }}\n", encoding="utf-8")
    build_vector_store(load_config(path))
    monkeypatch.setenv("RAG__VECTOR_STORE__TYPE", "memory")
    path.write_text("vector_store: { type: faiss }\n", encoding="utf-8")
    build_vector_store(load_config(path))
