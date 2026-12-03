"""Document loaders. Importing this package registers every built-in loader."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ragkit import registry
from ragkit.ingest.loaders import html, markdown, pdf, plaintext
from ragkit.models import Document
from ragkit.ports import Loader

__all__ = ["find_loader", "html", "load_path", "markdown", "pdf", "plaintext"]


def find_loader(path: str | Path, mime: str | None = None) -> Loader:
    """The first registered loader that accepts ``path`` (and optional MIME type)."""
    names = registry.available("loader")
    for name in names:
        loader: Loader = registry.create("loader", {"type": name})
        if loader.can_load(str(path), mime):
            return loader
    supported = ", ".join(names) if names else "none registered"
    raise ValueError(f"no loader for {str(path)!r} (mime={mime}); supported loaders: {supported}")


def load_path(path: str | Path, mime: str | None = None) -> Iterable[Document]:
    return find_loader(path, mime).load(str(path))
