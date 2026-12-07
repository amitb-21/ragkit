"""PostgreSQL for the integration tests (``pytest -m integration``). Start it with:

docker run -d --name ragkit-test-db -p 127.0.0.1:5433:5432 -e POSTGRES_USER=ragkit \
  -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=ragkit pgvector/pgvector:pg16

``RAGKIT_TEST_DSN`` names another server. Each test gets a schema of its own. The address is
127.0.0.1 because ``localhost`` first tries IPv6, which takes seconds to fail.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest

# no password: a throwaway database that listens on this machine only
DEFAULT_DSN = "postgresql://ragkit@127.0.0.1:5433/ragkit"


@pytest.fixture
def pg_dsn() -> Iterator[str]:
    """A connection string for an empty schema, dropped afterwards."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    server = os.environ.get("RAGKIT_TEST_DSN", DEFAULT_DSN)
    schema = f"test_{uuid.uuid4().hex[:12]}"
    try:
        admin = psycopg.connect(server, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as error:
        pytest.fail(f"no PostgreSQL for the integration tests (see this file): {error}")
    admin.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
    admin.execute(f"CREATE SCHEMA {schema}")
    try:
        # a lock timeout turns a test that would hang on another connection into a failure
        options = f"-c search_path={schema},public -c lock_timeout=10000"
        yield make_conninfo(server, options=options)
    finally:
        admin.execute(f"DROP SCHEMA {schema} CASCADE")
        admin.close()


@pytest.fixture
def open_pg_store(pg_dsn: str) -> Iterator[Callable[..., Any]]:
    """Opens stores on one schema. ``recover=True`` is a restart after a crash, so the earlier
    connections are gone with whatever they had not saved."""
    from ragkit.stores.vector.pgvector_store import PgVectorStore

    opened: list[PgVectorStore] = []

    def open_store(recover: bool = False) -> PgVectorStore:
        if recover:
            for store in opened:
                store.close()
        store = PgVectorStore(pg_dsn, recover=recover)
        opened.append(store)
        return store

    yield open_store
    for store in opened:
        store.close()
