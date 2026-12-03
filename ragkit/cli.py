"""Command-line interface. Commands are added step by step (see docs/IMPLEMENTATION_PLAN.md)."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Annotated

import typer

from ragkit.ingest.loaders import load_path
from ragkit.models import Document

app = typer.Typer(add_completion=False, no_args_is_help=True, help="ragkit command line.")


@app.callback()
def main() -> None:
    """ragkit command line."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def _snippet(text: str, width: int = 70) -> str:
    flat = " / ".join(part for part in text.split("\n") if part.strip())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def _print_tree(doc: Document) -> None:
    typer.echo(doc.doc_id)
    typer.echo(f"  title: {doc.title!r}   chars: {len(doc.text)}   hash: {doc.content_hash[:12]}")
    typer.echo(f"  metadata: {dict(doc.metadata)}")
    for section in doc.sections:
        label = " > ".join(section.heading_path) or "(no heading)"
        typer.echo(
            f"  section: {label} [{section.start}:{section.end}] ({len(section.blocks)} blocks)"
        )
        for block in section.blocks:
            extra = f" header={block.header!r}" if block.header else ""
            snippet = _snippet(doc.text[block.start : block.end])
            typer.echo(f"    - {block.kind} [{block.start}:{block.end}]{extra} {snippet!r}")


@app.command("debug-load")
def debug_load(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="File to load.")],
) -> None:
    """Load a document and print its sections and blocks as a tree."""
    try:
        for doc in load_path(path):
            _print_tree(doc)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
