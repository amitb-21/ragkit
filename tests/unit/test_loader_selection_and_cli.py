"""Tests for loader selection by path and the ``debug-load`` command."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragkit.cli import app
from ragkit.ingest.loaders import find_loader, load_path
from ragkit.ingest.loaders.html import HtmlLoader
from ragkit.ingest.loaders.markdown import MarkdownLoader
from ragkit.ingest.loaders.pdf import PdfLoader
from ragkit.ingest.loaders.plaintext import PlainTextLoader

runner = CliRunner()


@pytest.mark.parametrize(
    ("name", "mime", "expected"),
    [
        ("a.md", None, MarkdownLoader),
        ("a.html", None, HtmlLoader),
        ("a.pdf", None, PdfLoader),
        ("a.txt", None, PlainTextLoader),
        ("page", "text/html", HtmlLoader),
    ],
)
def test_find_loader(name: str, mime: str | None, expected: type) -> None:
    assert isinstance(find_loader(name, mime), expected)


def test_find_loader_unknown_type_lists_supported_loaders() -> None:
    with pytest.raises(ValueError, match=r"no loader.*data\.xyz.*html.*markdown.*pdf.*plaintext"):
        find_loader("data.xyz")


def test_load_path_uses_the_matching_loader(docs_dir: Path) -> None:
    (doc,) = list(load_path(docs_dir / "handbook.md"))
    assert doc.title == "HR Handbook"


def test_debug_load_prints_the_tree(docs_dir: Path) -> None:
    result = runner.invoke(app, ["debug-load", str(docs_dir / "handbook.md")])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "HR Handbook" in out
    assert "Leave Policy > Sick Leave" in out
    for kind in ("paragraph", "list", "table", "code"):
        assert kind in out
    assert "Leave type" in out  # table header is shown
    assert "owner" in out  # metadata is shown


def test_debug_load_works_for_pdf_and_html(docs_dir: Path) -> None:
    pdf = runner.invoke(app, ["debug-load", str(docs_dir / "expenses.pdf")])
    html = runner.invoke(app, ["debug-load", str(docs_dir / "remote-work.html")])
    assert pdf.exit_code == 0, pdf.output
    assert html.exit_code == 0, html.output
    assert "Expense Policy" in pdf.output
    assert "Eligibility > Equipment" in html.output


def test_debug_load_missing_file_fails_with_a_message(tmp_path: Path) -> None:
    result = runner.invoke(app, ["debug-load", str(tmp_path / "nope.md")])
    assert result.exit_code != 0
    assert "nope.md" in result.output


def test_debug_load_unknown_type_fails_with_a_message(tmp_path: Path) -> None:
    path = tmp_path / "data.xyz"
    path.write_text("x", encoding="utf-8")
    result = runner.invoke(app, ["debug-load", str(path)])
    assert result.exit_code != 0
    assert "no loader" in result.output
