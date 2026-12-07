"""Connecting to PostgreSQL and creating its tables."""

from __future__ import annotations

from importlib import resources
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_to_dict

MIGRATIONS = resources.files("ragkit.stores") / "migrations"  # shipped in the package
_MIGRATION_LOCK = 0x7261676B  # any constant: processes starting together migrate in turn


def connect(dsn: str) -> psycopg.Connection[Any]:
    """An autocommit connection. A failure is a ``ValueError`` that does not repeat the DSN."""
    try:
        conninfo_to_dict(dsn)
    except psycopg.Error:  # its message quotes the string, password included
        raise ValueError(
            "RAG__VECTOR_STORE__DSN is not a valid PostgreSQL connection string "
            "(expected a postgresql:// address with user, host, port and database)"
        ) from None
    try:
        return psycopg.connect(dsn, autocommit=True, connect_timeout=10)
    except psycopg.Error as error:
        reason = str(error).strip().splitlines()[-1] if str(error).strip() else "no reason given"
        raise ValueError(f"cannot connect to PostgreSQL: {reason}") from None


def _applied(db: psycopg.Connection[Any]) -> set[str]:
    # the schema tables would be created in, not any schema on the search path
    row = db.execute(
        "SELECT to_regclass(quote_ident(current_schema()) || '.schema_migrations')"
    ).fetchone()
    if row is None or row[0] is None:
        return set()
    return {name for (name,) in db.execute("SELECT name FROM schema_migrations").fetchall()}


def migrate(db: psycopg.Connection[Any]) -> None:
    """Apply the scripts that have not been applied. When there are none, no schema statement is
    run: even ``CREATE INDEX IF NOT EXISTS`` waits for a running ingest to commit, which would
    stall a server that starts during one."""
    scripts = sorted(
        (entry for entry in MIGRATIONS.iterdir() if entry.name.endswith(".sql")),
        key=lambda entry: entry.name,
    )
    if not scripts:
        raise ValueError(f"no migrations found in {MIGRATIONS}")
    if {script.name for script in scripts} <= _applied(db):
        return
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
        done = _applied(db)  # another process may have just done it
        db.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY)")
        for script in scripts:
            if script.name not in done:
                db.execute(script.read_text(encoding="utf-8").encode("utf-8"))
                db.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (script.name,))
