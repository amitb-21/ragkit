"""Tests for the ``debug-chunk`` command (offline: always with the words tokenizer)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from ragkit.cli import app

runner = CliRunner()


def run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["debug-chunk", *args])
    return result.exit_code, result.output


def test_structure_aware_output_shows_tokens_path_and_text(docs_dir: Path) -> None:
    code, out = run(
        str(docs_dir / "handbook.md"),
        "--tokenizer",
        "words",
        "--max-tokens",
        "60",
        "--min-tokens",
        "0",
    )
    assert code == 0, out
    assert "structure-aware" in out
    assert "tokens=" in out
    assert "Leave Policy > Sick Leave" in out
    assert "medical certificate" in out


def test_fixed_chunker_output(docs_dir: Path) -> None:
    code, out = run(
        str(docs_dir / "handbook.md"),
        "--chunker",
        "fixed",
        "--tokenizer",
        "words",
        "--max-tokens",
        "100",
    )
    assert code == 0, out
    assert "fixed" in out
    assert "tokens=" in out
    assert "Leave Policy >" not in out  # the baseline has no heading paths


def test_pages_are_shown_for_pdfs(docs_dir: Path) -> None:
    code, out = run(
        str(docs_dir / "split-paragraph.pdf"),
        "--tokenizer",
        "words",
        "--max-tokens",
        "25",
        "--min-tokens",
        "0",
    )
    assert code == 0, out
    assert "pages=[1, 2]" in out


def test_flags_are_shown(docs_dir: Path) -> None:
    code, out = run(
        str(docs_dir / "handbook.md"),
        "--tokenizer",
        "words",
        "--max-tokens",
        "40",
        "--min-tokens",
        "0",
    )
    assert code == 0, out
    assert "repeated_prefix" in out  # the handbook's leave-type table is split by rows


def test_unknown_chunker_lists_the_available_ones(docs_dir: Path) -> None:
    code, out = run(str(docs_dir / "handbook.md"), "--chunker", "nope", "--tokenizer", "words")
    assert code != 0
    assert "nope" in out and "fixed" in out and "structure-aware" in out


def test_missing_file_and_unusable_settings_fail_with_a_message(
    docs_dir: Path, tmp_path: Path
) -> None:
    code, out = run(str(tmp_path / "missing.md"), "--tokenizer", "words")
    assert code != 0
    assert "missing.md" in out
    code, out = run(
        str(docs_dir / "handbook.md"),
        "--tokenizer",
        "words",
        "--max-tokens",
        "10",
        "--min-tokens",
        "50",
    )
    assert code != 0
    assert "min_tokens" in out
