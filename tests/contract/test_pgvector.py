"""What is particular to the PostgreSQL store, beyond the shared contract (step 5.2)."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ragkit.config import AppConfig
from ragkit.ingest.manifest import PgManifest
from ragkit.models import Chunk, EmbedderFingerprint, Filter, ManifestEntry
from ragkit.ports import Manifest, VectorStore
from ragkit.stores.factory import build_vector_store
from ragkit.stores.lock import IndexLockedError, pg_writer_lock
from ragkit.stores.vector.pgvector_store import PgVectorStore

pytestmark = pytest.mark.integration

INDEX = "docs@v1"
FP = EmbedderFingerprint("test-model", 8)


def chunks(n: int) -> list[Chunk]:
    return [Chunk(f"c{i}", f"d{i}", f"t{i}", f"t{i}", 0, 1) for i in range(n)]


def vectors(n: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, 8)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_opening_a_store_while_an_ingest_is_writing_does_not_wait(pg_dsn: str) -> None:
    writer = PgVectorStore(pg_dsn)
    asyncio.run(writer.upsert(INDEX, chunks(3), vectors(3), embedder=FP))  # not saved
    PgVectorStore(pg_dsn).close()  # the lock timeout of the test turns a wait into a failure
    PgManifest(pg_dsn)
    writer.close()


def test_the_store_satisfies_the_port(pg_dsn: str) -> None:
    assert isinstance(PgVectorStore(pg_dsn), VectorStore)
    assert isinstance(PgManifest(pg_dsn), Manifest)


async def test_saving_builds_an_hnsw_index_for_that_index_and_search_uses_all_k(
    pg_dsn: str,
) -> None:
    import psycopg

    store = PgVectorStore(pg_dsn)
    await store.upsert(INDEX, chunks(300), vectors(300), embedder=FP)
    await store.save()
    with psycopg.connect(pg_dsn) as db:
        found = db.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
            "AND indexname LIKE 'chunks_hnsw_%'"
        ).fetchall()
    assert len(found) == 1 and "hnsw" in found[0][0] and INDEX in found[0][0]
    # more than pgvector's default candidate list of 40
    assert len(await store.search(INDEX, vectors(1, seed=5)[0], 150)) == 150
    await store.delete_doc(INDEX, "d0")
    await store.save()
    assert len(await store.search(INDEX, vectors(1, seed=5)[0], 300)) == 299


async def test_the_manifest_is_kept_per_index(pg_dsn: str) -> None:
    manifest = PgManifest(pg_dsn)
    entry = ManifestEntry("a", "/src/a", "a", "h1", True)
    await manifest.record(INDEX, [entry])
    await manifest.record("other@v1", [ManifestEntry("a", "", "a", "z")])
    await manifest.record(INDEX, [ManifestEntry("a", "/src/a", "a", "h2", True)])
    assert (await PgManifest(pg_dsn).entries(INDEX))["a"].fingerprint == "h2"
    await manifest.forget(INDEX, ["a", "never-there"])
    assert await manifest.entries(INDEX) == {}
    assert list(await manifest.entries("other@v1")) == ["a"]


def test_only_one_ingest_at_a_time(pg_dsn: str) -> None:
    with pg_writer_lock(pg_dsn), pytest.raises(IndexLockedError), pg_writer_lock(pg_dsn):
        pass
    with pg_writer_lock(pg_dsn):  # released
        pass


def test_ingest_command_and_search_against_postgres(pg_dsn: str, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from ragkit.cli import app

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n\nApples are red.", encoding="utf-8")
    config = tmp_path / "cfg.yaml"
    config.write_text(
        "chunker: { tokenizer: words }\n"
        "embedder: { type: fake, model: fake, dim: 16, cache_path: null }\n"
        "vector_store: { type: pgvector }\n",
        encoding="utf-8",
    )
    env = {"RAG__VECTOR_STORE__DSN": pg_dsn}
    runner = CliRunner()
    args = ["ingest", str(tmp_path / "docs"), "--config", str(config)]
    first = runner.invoke(app, args, env=env)
    assert first.exit_code == 0 and "1 new or changed" in first.output, first.output
    again = runner.invoke(app, args, env=env)
    assert "0 new or changed, 1 unchanged" in again.output, again.output
    found = runner.invoke(app, ["search", "apples", "--config", str(config)], env=env)
    assert "Apples are red." in found.output, found.output


def test_tables_of_a_schema_further_down_the_search_path_do_not_count(pg_dsn: str) -> None:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    PgVectorStore(pg_dsn).close()  # tables in the test's schema
    first = conninfo_to_dict(pg_dsn)["options"].split("search_path=")[1].split(",")[0]
    second = f"{first}_b"
    with psycopg.connect(pg_dsn, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {second}".encode())
        try:
            options = f"-c search_path={second},{first},public -c lock_timeout=10000"
            PgVectorStore(make_conninfo(pg_dsn, options=options)).close()
            made = db.execute(
                "SELECT count(*) FROM pg_tables WHERE schemaname = %s", (second,)
            ).fetchone()
            assert made is not None and made[0] == 5  # chunks, meta, generations, manifest, record
        finally:
            db.execute(f"DROP SCHEMA {second} CASCADE".encode())


# --- the connection pool ---


def _hold_every_search(store: PgVectorStore, parties: int) -> set[int]:
    """Make each exact search wait, holding its connection, until ``parties`` of them are inside
    the database at once. Returns the server processes (connections) that took part."""
    pids: set[int] = set()
    together = threading.Barrier(parties, timeout=5)
    search = store._exact

    def held(db: Any, *args: Any) -> Any:
        row = db.execute("SELECT pg_backend_pid()").fetchone()
        pids.add(row[0])
        together.wait()  # BrokenBarrierError if the others cannot get a connection
        return search(db, *args)

    store._exact = held  # type: ignore[method-assign]
    return pids


async def test_concurrent_searches_run_on_separate_connections(pg_dsn: str) -> None:
    store = PgVectorStore(pg_dsn, pool_size=4)
    await store.upsert(INDEX, chunks(5), vectors(5), embedder=FP)
    await store.save()
    pids = _hold_every_search(store, 4)
    flt = Filter(any_of={"acl": ["nobody"]})  # a filtered search is the exact one
    query = vectors(1, seed=3)[0]
    await asyncio.gather(*(store.search(INDEX, query, 3, flt) for _ in range(4)))
    assert len(pids) == 4
    store.close()


async def test_a_writer_reads_its_own_unsaved_chunks_while_others_do_not(pg_dsn: str) -> None:
    writer, reader = PgVectorStore(pg_dsn, pool_size=2), PgVectorStore(pg_dsn, pool_size=2)
    await writer.upsert(INDEX, chunks(3), vectors(3), embedder=FP)
    mine = await asyncio.gather(*(writer.list_chunks(INDEX) for _ in range(5)))
    assert [len(found) for found in mine] == [3] * 5
    assert await reader.list_chunks(INDEX) == []
    await writer.save()
    assert len(await reader.list_chunks(INDEX)) == 3
    writer.close()
    reader.close()


async def test_closing_without_saving_leaves_nothing_and_no_connections(pg_dsn: str) -> None:
    import psycopg
    from psycopg.conninfo import make_conninfo

    dsn = make_conninfo(pg_dsn, application_name="ragkit-close-test")
    store = PgVectorStore(dsn, pool_size=3)
    await store.upsert(INDEX, chunks(3), vectors(3), embedder=FP)
    store.close()
    store.close()  # harmless
    with psycopg.connect(pg_dsn) as db:
        for _ in range(50):  # the server notices a closed connection a moment later
            row = db.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE application_name = %s",
                ("ragkit-close-test",),
            ).fetchone()
            if row == (0,):
                break
            await asyncio.sleep(0.1)
        assert row == (0,)
        assert db.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


def test_the_pool_size_comes_from_the_configuration(pg_dsn: str) -> None:
    config = AppConfig(vector_store={"type": "pgvector", "dsn": pg_dsn, "pool_size": 3})
    store = build_vector_store(config)
    assert isinstance(store, PgVectorStore) and store.pool_size == 3
    store.close()


def test_the_migrate_command_creates_the_tables(pg_dsn: str, tmp_path: Path) -> None:
    import psycopg
    from typer.testing import CliRunner

    from ragkit.cli import app

    config = tmp_path / "cfg.yaml"
    config.write_text("vector_store: { type: pgvector }\n", encoding="utf-8")
    env = {"RAG__VECTOR_STORE__DSN": pg_dsn}
    done = CliRunner().invoke(app, ["migrate", "--config", str(config)], env=env)
    assert done.exit_code == 0 and "up to date" in done.output, done.output
    with psycopg.connect(pg_dsn) as db:
        assert db.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
