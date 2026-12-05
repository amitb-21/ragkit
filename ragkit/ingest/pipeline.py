"""Ingestion: files in, chunks in the vector store and the keyword index (design section 7).

Not yet incremental: every document given is chunked and embedded again (the embedding cache makes
that cheap) and replaces whatever was stored under its ID. The manifest of content hashes and the
removal of documents that disappeared from the source come in step 5.1.

A file's document ID is its path relative to the ingest root: the directory that was named, or the
folder of a file that was named directly. So the same source gets the same IDs however the path is
spelled, and the process that ingests should open the vector store as the writer (``recover``).
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from ragkit.models import Chunk, Document
from ragkit.ports import Chunker, Embedder, KeywordIndex, Loader, VectorStore

DEFAULT_BATCH_SIZE = 64  # documents


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    batches: int = 0


class SourceFile(NamedTuple):
    path: Path  # where to read it
    loader: Loader
    doc_id: str  # relative to the ingest root, with forward slashes


@dataclass
class Discovery:
    files: list[SourceFile] = field(default_factory=list)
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
    """Which files to ingest, with which loader and under which document ID. Each file appears once.

    A path that does not exist, or a file named directly that no loader accepts, is an error; files
    merely found inside a directory are skipped and listed. Two different files that would get the
    same ID are an error too, because one would silently replace the other.
    """
    for root in paths:
        if not root.exists():
            raise ValueError(f"path not found: {root}")
    found = Discovery()
    seen: set[Path] = set()
    by_id: dict[str, Path] = {}
    # Directories first, so a file that is also named directly keeps its ID within the directory.
    for root in sorted(paths, key=Path.is_file):
        named = root.is_file()
        for path in [root] if named else _walk(root):
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            loader = _loader_for(path, loaders)
            if loader is None:
                if named:
                    raise ValueError(f"no configured loader accepts {path}")
                found.skipped.append(path)
                continue
            doc_id = key.name if named else path.relative_to(root).as_posix()
            if doc_id in by_id:
                raise ValueError(
                    f"two files would get the same document ID {doc_id!r}: "
                    f"{by_id[doc_id].as_posix()} and {path.as_posix()}; ingest the folder that "
                    "contains both instead"
                )
            by_id[doc_id] = path
            found.files.append(SourceFile(path, loader, doc_id))
    return found


def _with_id(document: Document, file: SourceFile) -> Document:
    """Replace the path a loader built the document ID from with the file's root-relative ID."""
    given = file.path.as_posix()
    if not document.doc_id.startswith(given):
        return document  # the loader chose an ID of its own
    doc_id = file.doc_id + document.doc_id.removeprefix(given)
    metadata = dict(document.metadata)
    if metadata.get("source") == document.doc_id:
        metadata["source"] = doc_id
    return dataclasses.replace(document, doc_id=doc_id, metadata=metadata)


def read_documents(
    files: Iterable[SourceFile], failures: list[tuple[Path, str]]
) -> Iterator[Document]:
    """Load the files one by one. A file that cannot be loaded is added to ``failures``."""
    for file in files:
        try:
            documents = list(file.loader.load(str(file.path)))
        except Exception as error:  # parsers raise many types; one bad file must not stop the run
            failures.append((file.path, str(error) or type(error).__name__))
            continue
        yield from (_with_id(document, file) for document in documents)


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

    async def ingest(
        self,
        index: str,
        docs: Iterable[Document],
        *,
        progress: Callable[[IngestReport], None] | None = None,
    ) -> IngestReport:
        """Add or replace ``docs`` in ``index``, saving the vector store after each batch (after
        which ``progress`` is told the totals so far)."""
        # First of all: with another embedder, deleting old chunks would only lose them.
        await self._store.check_embedder(index, self._embedder.fingerprint)
        report = IngestReport()
        for batch in itertools.batched(docs, self._batch_size):
            report.chunks += await self._ingest_batch(index, batch)
            report.documents += len(batch)
            report.batches += 1
            if progress is not None:
                progress(report)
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
