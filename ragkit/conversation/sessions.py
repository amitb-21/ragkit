"""A session store in SQLite (design 11.7): the last turns of each conversation, with a time to
live, behind the ``SessionStore`` port. Redis comes in Phase 6."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ragkit.models import Turn
from ragkit.registry import register


class SessionAccessError(PermissionError):
    """The session exists and belongs to another user."""


def _require(value: str, what: str) -> str:
    if not value.strip():
        raise ValueError(f"the {what} ID is blank")
    return value


@register("session_store", "sqlite")
class SQLiteSessionStore:
    """``ttl_s`` is counted from the session's last turn. ``keep_turns`` bounds what is stored.
    Calls are short and synchronous (one local file), serialised by a lock."""

    def __init__(
        self,
        path: str | Path = "data/sessions.sqlite",
        *,
        ttl_s: float = 1800,
        keep_turns: int = 20,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_s <= 0 or keep_turns <= 0:
            raise ValueError("ttl_s and keep_turns must be positive")
        self._ttl = ttl_s
        self._keep = keep_turns
        self._clock = clock
        self._lock = threading.Lock()
        location = str(path)
        if location != ":memory:":
            Path(location).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(location, check_same_thread=False)
        with self._lock, self._db:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, updated_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
                    cited TEXT NOT NULL, PRIMARY KEY (session_id, seq));
                """
            )
            self._db.execute("PRAGMA foreign_keys = ON")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _owner(self, session_id: str) -> tuple[str, float] | None:
        row = self._db.execute(
            "SELECT user_id, updated_at FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return None if row is None else (str(row[0]), float(row[1]))

    def _forget(self, session_id: str) -> None:
        self._db.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        self._db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def _live_owner(self, session_id: str) -> str | None:
        """The session's owner, or None if it does not exist or has expired (and is removed)."""
        found = self._owner(session_id)
        if found is None:
            return None
        if self._clock() - found[1] > self._ttl:
            self._forget(session_id)
            return None
        return found[0]

    def _check(self, session_id: str, user_id: str) -> str | None:
        _require(session_id, "session")
        _require(user_id, "user")
        owner = self._live_owner(session_id)
        if owner is not None and owner != user_id:
            raise SessionAccessError(f"session {session_id!r} belongs to another user")
        return owner

    async def history(self, session_id: str, user_id: str, max_turns: int) -> list[Turn]:
        with self._lock, self._db:
            if self._check(session_id, user_id) is None or max_turns <= 0:
                return []
            rows = self._db.execute(
                "SELECT question, answer, cited FROM turns WHERE session_id = ? "
                "ORDER BY seq DESC LIMIT ?",
                (session_id, max_turns),
            ).fetchall()
        return [Turn(str(q), str(a), tuple(json.loads(c))) for q, a, c in reversed(rows)]

    async def append(self, session_id: str, user_id: str, turn: Turn) -> None:
        with self._lock, self._db:
            owner = self._check(session_id, user_id)
            now = self._clock()
            if owner is None:
                self._db.execute(
                    "INSERT INTO sessions (session_id, user_id, updated_at) VALUES (?, ?, ?)",
                    (session_id, user_id, now),
                )
            else:
                self._db.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id)
                )
            top = self._db.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM turns WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            self._db.execute(
                "INSERT INTO turns (session_id, seq, question, answer, cited) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, top + 1, turn.question, turn.answer, json.dumps(turn.cited_chunk_ids)),
            )
            self._db.execute(
                "DELETE FROM turns WHERE session_id = ? AND seq <= ?",
                (session_id, top + 1 - self._keep),
            )

    async def delete(self, session_id: str, user_id: str) -> None:
        with self._lock, self._db:
            self._check(session_id, user_id)
            self._forget(session_id)
