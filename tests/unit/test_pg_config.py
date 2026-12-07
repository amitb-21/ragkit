"""Choosing the PostgreSQL store from configuration; no server is contacted (step 5.2)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import psycopg
import pytest

from ragkit.config import AppConfig, load_config
from ragkit.stores.factory import build_manifest, build_vector_store, ingest_lock

ROOT = Path(__file__).resolve().parents[2]
MADE_UP = "made-up-password"  # joined in, so no file reads like a real address


def test_the_base_configuration_can_be_switched_to_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """base.yaml names the default path, which a database store does not use."""
    monkeypatch.setenv("RAG__VECTOR_STORE__TYPE", "pgvector")
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", f"postgresql://u:{MADE_UP}@db.invalid/none")

    def refuse(*args: object, **kwargs: object) -> None:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", refuse)  # no server is contacted
    config = load_config(ROOT / "configs" / "base.yaml")
    with pytest.raises(ValueError, match="cannot connect") as refused:  # got as far as connecting
        build_vector_store(config)
    assert MADE_UP not in str(refused.value)


@pytest.mark.parametrize(
    "dsn",
    [
        f"postgresq://u:{MADE_UP}@db/x",
        f"postgresql://u:{MADE_UP}%zz@db/x",
        f"host=db password {MADE_UP}",
    ],
)
def test_a_mistyped_connection_string_is_not_repeated(dsn: str) -> None:
    config = AppConfig(vector_store={"type": "pgvector", "dsn": dsn})
    with pytest.raises(ValueError, match="RAG__VECTOR_STORE__DSN") as refused:
        build_vector_store(config)
    assert MADE_UP not in str(refused.value)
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
        vector_store={"type": "pgvector", "dsn": f"postgresql://u:{MADE_UP}@db/x"}
    )
    assert MADE_UP not in str(with_password.model_dump()) + repr(with_password)
    assert with_password.config_hash() == AppConfig(vector_store={"type": "pgvector"}).config_hash()


def test_a_connection_string_in_the_environment_does_not_bother_other_stores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """It lives in .env, where every command finds it, whichever store the config names."""
    monkeypatch.setenv("RAG__VECTOR_STORE__DSN", f"postgresql://u:{MADE_UP}@127.0.0.1:1/none")
    path = tmp_path / "faiss.yaml"
    index = (tmp_path / "index").as_posix()
    path.write_text(f"vector_store: {{ type: faiss, path: '{index}' }}\n", encoding="utf-8")
    build_vector_store(load_config(path))
    monkeypatch.setenv("RAG__VECTOR_STORE__TYPE", "memory")
    path.write_text("vector_store: { type: faiss }\n", encoding="utf-8")
    build_vector_store(load_config(path))


def test_the_pool_size_is_a_setting_of_the_postgres_store_only(tmp_path: Path) -> None:
    assert AppConfig().vector_store.pool_size >= 2
    with pytest.raises(ValueError, match="pool_size"):
        AppConfig(vector_store={"type": "pgvector", "pool_size": 0})
    faiss = AppConfig(vector_store={"type": "faiss", "path": str(tmp_path / "i"), "pool_size": 4})
    with pytest.raises(ValueError, match=r"vector_store\.pool_size.*does not take"):
        build_vector_store(faiss)


def test_the_migrations_are_inside_the_package() -> None:
    scripts = resources.files("ragkit.stores") / "migrations"
    assert "001_chunks.sql" in [entry.name for entry in scripts.iterdir()]
