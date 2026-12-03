"""Command-line interface. Commands are added step by step (see docs/IMPLEMENTATION_PLAN.md)."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Annotated

import typer

from ragkit import registry
from ragkit.config import load_config
from ragkit.ingest import chunkers as _chunkers  # noqa: F401  (registers the chunkers)
from ragkit.ingest.loaders import load_path
from ragkit.models import Chunk, Document
from ragkit.ports import Chunker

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


_FLAGS = ("hard_split", "repeated_prefix", "oversize_unit", "oversize_unit_split")


def _print_chunk(index: int, chunk: Chunk) -> None:
    meta = chunk.metadata
    parts = [f"#{index}", f"tokens={meta['tokens']}"]
    if meta.get("overlap_tokens"):
        parts.append(f"overlap={meta['overlap_tokens']}")
    parts.append(f"path={' > '.join(chunk.heading_path)!r}")
    parts.append(f"span=[{chunk.start}:{chunk.end}]")
    if "pages" in meta:
        parts.append(f"pages={meta['pages']}")
    flags = [flag for flag in _FLAGS if meta.get(flag)]
    if flags:
        parts.append(f"flags={flags}")
    typer.echo("  " + " ".join(parts) + f" {_snippet(chunk.text, 60)!r}")


@app.command("debug-chunk")
def debug_chunk(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="File to chunk.")],
    chunker: Annotated[
        str, typer.Option("--chunker", help="Chunker type: structure-aware or fixed.")
    ] = "structure-aware",
    max_tokens: Annotated[int | None, typer.Option("--max-tokens")] = None,
    min_tokens: Annotated[int | None, typer.Option("--min-tokens")] = None,
    tokenizer: Annotated[
        str | None,
        typer.Option(
            "--tokenizer", help="Token counter (default: the config's; 'words' is offline)."
        ),
    ] = None,
) -> None:
    """Load a document, chunk it, and print every chunk with its token count and heading path."""
    spec = load_config().chunker_spec()
    spec["type"] = chunker
    if max_tokens is not None:
        spec["max_tokens"] = max_tokens
    if min_tokens is not None:
        spec["min_tokens"] = min_tokens
    if tokenizer is not None:
        spec["tokenizer"] = tokenizer
    try:
        built: Chunker = registry.create("chunker", spec)
        for doc in load_path(path):
            chunks = built.split(doc)
            typer.echo(
                f"{doc.doc_id}  chunker={chunker} tokenizer={spec['tokenizer']} "
                f"max_tokens={spec['max_tokens']} chunks={len(chunks)}"
            )
            for index, chunk in enumerate(chunks):
                _print_chunk(index, chunk)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
