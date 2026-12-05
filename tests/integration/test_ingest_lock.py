"""Only one ingest may write to an index directory at a time."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragkit.cli import app
from ragkit.stores.lock import LOCK_FILE, IndexLockedError, writer_lock

HOLDER = """
import sys
from ragkit.stores.lock import writer_lock
with writer_lock(sys.argv[1]):
    print("locked", flush=True)
    sys.stdin.read()
"""


@contextmanager
def another_process_holding_the_lock(directory: Path) -> Iterator[subprocess.Popen[str]]:
    process = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(directory)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"
        yield process
    finally:
        process.kill()
        process.communicate(timeout=30)


def config_file(tmp_path: Path, store: str = "faiss") -> str:
    path = tmp_path / "cfg.yaml"
    where = f", path: '{(tmp_path / 'idx').as_posix()}'" if store == "faiss" else ""
    path.write_text(
        "chunker: { tokenizer: words, min_tokens: 0 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: {store}{where} }}\n",
        encoding="utf-8",
    )
    return str(path)


def run(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, list(args))
    return result.exit_code, result.output


def test_a_second_ingest_fails_with_a_clear_message_and_changes_nothing(
    docs_dir: Path, tmp_path: Path
) -> None:
    config = config_file(tmp_path)
    index_dir = tmp_path / "idx"
    assert run("ingest", str(docs_dir), "--config", config)[0] == 0
    before = {p.name: p.read_bytes() for p in index_dir.iterdir() if p.name != LOCK_FILE}

    with another_process_holding_the_lock(index_dir):
        code, out = run("ingest", str(docs_dir), "--config", config)
        assert code == 1, out
        assert "another ingest" in out
        assert LOCK_FILE in out
        assert "Traceback" not in out
        after = {p.name: p.read_bytes() for p in index_dir.iterdir() if p.name != LOCK_FILE}
        assert after == before
        code, out = run("search", "sick leave", "--mode", "bm25", "--config", config)
        assert code == 0, out  # reading is not blocked
        assert "1. " in out


def test_the_lock_of_a_process_that_died_does_not_block_the_next_ingest(
    docs_dir: Path, tmp_path: Path
) -> None:
    config = config_file(tmp_path)
    with another_process_holding_the_lock(tmp_path / "idx") as holder:
        holder.kill()
        holder.wait(timeout=30)
    assert (tmp_path / "idx").is_dir()
    code, out = run("ingest", str(docs_dir), "--config", config)
    assert code == 0, out


def test_the_lock_is_released_after_a_normal_ingest_and_after_a_failed_one(
    docs_dir: Path, tmp_path: Path
) -> None:
    config = config_file(tmp_path)
    for _ in range(2):
        assert run("ingest", str(docs_dir), "--config", config)[0] == 0
    with pytest.raises(RuntimeError), writer_lock(tmp_path / "idx"):
        raise RuntimeError("ingest failed")
    with writer_lock(tmp_path / "idx"):
        pass


def test_two_holders_in_one_process_are_refused_too(tmp_path: Path) -> None:
    refused = pytest.raises(IndexLockedError, match="another ingest")
    with writer_lock(tmp_path), refused, writer_lock(tmp_path):
        pass


def test_the_memory_store_has_no_directory_to_lock(
    docs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code, out = run("ingest", str(docs_dir), "--config", config_file(tmp_path, "memory"))
    assert code == 0, out
    assert not (tmp_path / "data").exists()
