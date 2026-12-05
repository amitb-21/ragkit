"""Ingestion: files in, chunks in the vector store and the keyword index (design section 7).

Not yet incremental: every document given is chunked and embedded again (the embedding cache makes
that cheap) and replaces whatever was stored under its ID. The manifest of content hashes and the
removal of documents that disappeared from the source come in step 5.1.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ragkit.models import Chunk, Document
from ragkit.ports import Chunker, Embedder, KeywordIndex, Loader, VectorStore

DEFAULT_BATCH_SIZE = 64  # documents


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    batches: int = 0


@dataclass
class Discovery:
    files: list[tuple[Path, Loader]] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)  # found in a directory, no loader for them


def _loader_for(path: Path, loaders: Sequence[Loader]) -> Loader | None:
    return next((loader for loader in loaders if loader.can_load(str(path), None)), None)


def _walk(directory: Path) -> list[Path]:
    """The files under ``directory`` in a stable order, without hidden files and directories."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )


def discover_files(paths: Sequence[Path], loaders: Sequence[Loader]) -> Discovery:
    """Which files to ingest, and with which loader. Each file appears once.

    A path that does not exist, or a file named directly that no loader accepts, is an error; files
    merely found inside a directory are skipped and listed.
    """
    found = Discovery()
    seen: set[Path] = set()
    for root in paths:
        if not root.exists():
            raise ValueError(f"path not found: {root}")
        named = root.is_file()
        for path in [root] if named else _walk(root):
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            loader = _loader_for(path, loaders)
            if loader is not None:
                found.files.append((path, loader))
            elif named:
                raise ValueError(f"no configured loader accepts {path}")
            else:
                found.skipped.append(path)
    return found


def read_documents(
    files: Iterable[tuple[Path, Loader]], failures: list[tuple[Path, str]]
) -> Iterator[Document]:
    """Load the files one by one. A file that cannot be loaded is added to ``failures``."""
    for path, loader in files:
        try:
            documents = list(loader.load(str(path)))
        except Exception as error:  # parsers raise many types; one bad file must not stop the run
            failures.append((path, str(error) or type(error).__name__))
            continue
        yield from documents


class IngestPipeline:
    def __init__(
        self,
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        keyword: KeywordIndex | None = None,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._keyword = keyword
        self._batch_size = batch_size

    async def ingest(self, index: str, docs: Iterable[Document]) -> IngestReport:
        """Add or replace ``docs`` in ``index``, saving the vector store after each batch."""
        # First of all: with another embedder, deleting old chunks would only lose them.
        await self._store.check_embedder(index, self._embedder.fingerprint)
        report = IngestReport()
        for batch in itertools.batched(docs, self._batch_size):
            report.chunks += await self._ingest_batch(index, batch)
            report.documents += len(batch)
            report.batches += 1
        return report

    async def _ingest_batch(self, index: str, batch: Sequence[Document]) -> int:
        """Store and save one batch; returns the number of chunks."""
        seen: set[str] = set()
        for doc in batch:
            if doc.doc_id in seen:
                raise ValueError(f"document {doc.doc_id!r} appears twice in one batch")
            seen.add(doc.doc_id)
        chunks: list[Chunk] = [chunk for doc in batch for chunk in self._chunker.split(doc)]
        # Everything that can fail on the content happens before anything is deleted.
        vectors = await self._embedder.embed_documents([c.embed_text for c in chunks])
        for doc in batch:
            await self._store.delete_doc(index, doc.doc_id)
            if self._keyword is not None:
                await self._keyword.delete_doc(index, doc.doc_id)
        if chunks:
            await self._store.upsert(index, chunks, vectors, embedder=self._embedder.fingerprint)
            if self._keyword is not None:
                await self._keyword.upsert(index, chunks)
        await self._store.save()
        return len(chunks)
