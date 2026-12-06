"""The session store (design 11.7): short-term history per user, with a time to live."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.conversation.sessions import SessionAccessError, SQLiteSessionStore
from ragkit.models import Turn


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def turn(n: int) -> Turn:
    return Turn(f"question {n}", f"answer {n}", (f"chunk-{n}",))


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path: Path, clock: Clock) -> SQLiteSessionStore:
    return SQLiteSessionStore(tmp_path / "sessions.sqlite", ttl_s=60, keep_turns=5, clock=clock)


async def test_history_is_the_last_turns_in_order(store: SQLiteSessionStore) -> None:
    for n in range(1, 5):
        await store.append("s1", "ann", turn(n))
    got = await store.history("s1", "ann", max_turns=3)
    assert [t.question for t in got] == ["question 2", "question 3", "question 4"]
    assert got[-1].cited_chunk_ids == ("chunk-4",)
    assert got[-1].answer == "answer 4"
    assert await store.history("s1", "ann", max_turns=0) == []


async def test_an_unknown_session_has_no_history(store: SQLiteSessionStore) -> None:
    assert await store.history("nobody", "ann", max_turns=3) == []


async def test_another_users_session_is_rejected_everywhere(store: SQLiteSessionStore) -> None:
    await store.append("s1", "ann", turn(1))
    with pytest.raises(SessionAccessError):
        await store.history("s1", "bob", max_turns=3)
    with pytest.raises(SessionAccessError):
        await store.append("s1", "bob", turn(2))
    with pytest.raises(SessionAccessError):
        await store.delete("s1", "bob")
    assert [t.question for t in await store.history("s1", "ann", 3)] == ["question 1"]


async def test_an_expired_session_has_empty_history_and_can_be_taken_over(
    store: SQLiteSessionStore, clock: Clock
) -> None:
    await store.append("s1", "ann", turn(1))
    clock.now += 59
    assert len(await store.history("s1", "ann", 3)) == 1
    clock.now += 61  # more than ttl_s after the last turn
    assert await store.history("s1", "ann", 3) == []
    assert await store.history("s1", "bob", 3) == []  # expired: nobody owns it any more
    await store.append("s1", "bob", turn(9))
    assert [t.question for t in await store.history("s1", "bob", 3)] == ["question 9"]


async def test_each_turn_renews_the_time_to_live(store: SQLiteSessionStore, clock: Clock) -> None:
    await store.append("s1", "ann", turn(1))
    clock.now += 50
    await store.append("s1", "ann", turn(2))
    clock.now += 50
    assert len(await store.history("s1", "ann", 5)) == 2


async def test_only_the_newest_turns_are_kept(store: SQLiteSessionStore) -> None:
    for n in range(1, 9):
        await store.append("s1", "ann", turn(n))
    got = await store.history("s1", "ann", max_turns=50)
    assert [t.question for t in got] == [f"question {n}" for n in range(4, 9)]


async def test_delete_forgets_the_conversation_and_is_harmless_twice(
    store: SQLiteSessionStore,
) -> None:
    await store.append("s1", "ann", turn(1))
    await store.delete("s1", "ann")
    assert await store.history("s1", "ann", 3) == []
    await store.delete("s1", "ann")
    await store.delete("never-existed", "ann")


async def test_sessions_are_separate_and_survive_reopening_the_file(
    tmp_path: Path, clock: Clock
) -> None:
    path = tmp_path / "s.sqlite"
    first = SQLiteSessionStore(path, ttl_s=60, clock=clock)
    await first.append("a", "ann", turn(1))
    await first.append("b", "ann", turn(2))
    first.close()
    again = SQLiteSessionStore(path, ttl_s=60, clock=clock)
    assert [t.question for t in await again.history("a", "ann", 3)] == ["question 1"]
    assert [t.question for t in await again.history("b", "ann", 3)] == ["question 2"]
    again.close()


async def test_a_blank_user_or_session_id_is_refused(store: SQLiteSessionStore) -> None:
    with pytest.raises(ValueError, match="session"):
        await store.append("", "ann", turn(1))
    with pytest.raises(ValueError, match="user"):
        await store.history("s1", " ", 3)
