"""Ingestion: files in, chunks in the vector store and the keyword index (design section 7).

With a manifest it is incremental and idempotent (design 7.4): a document whose chunks are unchanged
is not embedded or written again, and ``sync`` also removes the documents whose files disappeared
from a folder it was given. For a changed document the manifest entry is dropped first and written
last, so a crash means the document is done again, never taken for unchanged.

A file's document ID is its path relative to the ingest root: the directory that was named, or the
folder of a file that was named directly. A file is stored once, however it is named: it keeps the
ID it has, except that an ID got by naming the file alone gives way to the ID within a folder that
is ingested later. The process that ingests should open the vector store as the writer
(``recover``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from ragkit.models import Chunk, Document, ManifestEntry
from ragkit.ports import Chunker, Embedder, KeywordIndex, Loader, Manifest, VectorStore

DEFAULT_BATCH_SIZE = 64  # documents


@dataclass
class IngestReport:
    documents: int = 0  # seen
    chunks: int = 0  # written
    batches: int = 0
    updated: int = 0  # new or changed, so written
    unchanged: int = 0
    deleted: list[str] = field(default_factory=list)  # document IDs removed by ``sync``


class Origin(NamedTuple):
    """Where a document came from, as the manifest records it."""

    source: str  # the file, as an absolute path
    file_id: str  # the ID of the file (its documents' IDs start with it)
    named: bool  # the ID comes from naming the file, not a folder that holds it


class SourceFile(NamedTuple):
    path: Path  # where to read it
    loader: Loader
    doc_id: str  # relative to the ingest root, with forward slashes
    named: bool = False  # given by itself rather than found in a directory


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
            found.files.append(SourceFile(path, loader, doc_id, named))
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


@dataclass
class SyncResult:
    report: IngestReport
    skipped: list[Path]  # no loader for them
    failures: list[tuple[Path, str]]  # could not be loaded; their old version is kept
    untracked: int  # documents in the index the manifest does not know: never removed


def _source(path: Path) -> str:
    return path.resolve().as_posix()


def _same(source: str) -> str:
    return os.path.normcase(source)  # Windows paths differ in case only


def _fingerprint(chunks: Sequence[Chunk]) -> str:
    """Everything stored for a document: its text, metadata and how it was cut."""
    data = [
        [c.chunk_id, c.text, c.embed_text, c.start, c.end, list(c.heading_path), dict(c.metadata)]
        for c in chunks
    ]
    encoded = json.dumps(data, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _assign_ids(
    files: Sequence[SourceFile], entries: Mapping[str, ManifestEntry]
) -> list[tuple[SourceFile, Origin]]:
    """The ID of every file, given what the manifest already holds. Raises before anything is
    written if two different files would share one."""
    known = {_same(e.source): e for e in entries.values() if e.source}
    assigned: list[tuple[SourceFile, Origin]] = []
    for file in files:
        source = _source(file.path)
        entry = known.get(_same(source))
        if entry is not None and not (entry.named and not file.named):
            file_id, named = entry.file_id, entry.named
        else:
            file_id, named = file.doc_id, file.named
        assigned.append((file._replace(doc_id=file_id), Origin(source, file_id, named)))
    now = {_same(origin.source) for _, origin in assigned}
    taken = {
        e.file_id: e.source
        for e in entries.values()
        if e.source and _same(e.source) not in now and Path(e.source).is_file()
    }
    for _, origin in assigned:
        if origin.file_id in taken:
            raise ValueError(
                f"two files would get the same document ID {origin.file_id!r}: "
                f"{taken[origin.file_id]} and {origin.source}; ingest the folder that contains "
                "both, or use another collection"
            )
        taken[origin.file_id] = origin.source
    return assigned


class IngestPipeline:
    def __init__(
        self,
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        keyword: KeywordIndex | None = None,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        manifest: Manifest | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._keyword = keyword
        self._batch_size = batch_size
        self._manifest = manifest

    async def ingest(
        self,
        index: str,
        docs: Iterable[Document],
        *,
        progress: Callable[[IngestReport], None] | None = None,
        origins: Mapping[str, Origin] | None = None,
    ) -> IngestReport:
        """Add or replace ``docs`` in ``index``, saving the vector store after each batch (after
        which ``progress`` is told the totals so far). With a manifest, documents that have not
        changed are left alone; ``origins`` (by document ID, filled by the time a document is
        read) says which file each came from."""
        # First of all: with another embedder, deleting old chunks would only lose them.
        await self._store.check_embedder(index, self._embedder.fingerprint)
        report = IngestReport()
        stored = {} if self._manifest is None else await self._stored(index)
        for batch in itertools.batched(docs, self._batch_size):
            await self._ingest_batch(index, batch, stored, origins or {}, report)
            report.documents += len(batch)
            report.batches += 1
            if progress is not None:
                progress(report)
        return report

    async def sync(
        self,
        index: str,
        paths: Sequence[Path],
        loaders: Sequence[Loader],
        *,
        prune_missing: bool = False,
    ) -> SyncResult:
        """Bring ``index`` up to date with the files and folders ``paths``: ingest what is new or
        changed, and remove what came from a file that is gone from one of the folders. A path that
        does not exist is an error, unless ``prune_missing``: then the documents that came from it
        are removed."""
        if self._manifest is None:
            raise ValueError("syncing needs a manifest")
        missing = [path.resolve() for path in paths if prune_missing and not path.exists()]
        paths = [path for path in paths if not (prune_missing and not path.exists())]
        found = discover_files(paths, loaders)
        await self._store.check_embedder(index, self._embedder.fingerprint)
        known = await self._manifest.entries(index)
        for root in missing:  # refused before anything is written: it may be a typing mistake
            if not any(e.source and Path(e.source).is_relative_to(root) for e in known.values()):
                raise ValueError(f"nothing was ingested from {root.as_posix()}")
        assigned = _assign_ids(found.files, known)
        failures: list[tuple[Path, str]] = []
        origins: dict[str, Origin] = {}
        loaded: set[str] = set()  # files read successfully

        def documents() -> Iterator[Document]:
            for file, origin in assigned:
                before = len(failures)
                for document in read_documents([file], failures):
                    origins[document.doc_id] = origin
                    yield document
                if len(failures) == before:
                    loaded.add(_same(origin.source))

        report = await self.ingest(index, documents(), origins=origins)
        folders = [path.resolve() for path in paths if path.is_dir()]

        def gone(entry: ManifestEntry) -> bool:
            if _same(entry.source) in loaded:
                return True  # its file no longer yields this ID
            source = Path(entry.source)
            roots = [*folders, *missing]
            return not source.is_file() and any(source.is_relative_to(r) for r in roots)

        entries = await self._manifest.entries(index)
        stale = sorted(
            doc_id
            for doc_id, entry in entries.items()
            if doc_id not in origins and entry.source and gone(entry)
        )
        if stale:
            await self._delete(index, stale)
            await self._store.save()
            await self._manifest.forget(index, stale)
            report.deleted = stale
        untracked = set(await self._stored(index)) - set(await self._manifest.entries(index))
        return SyncResult(report, found.skipped, failures, len(untracked))

    async def _stored(self, index: str) -> dict[str, set[str]]:
        """The chunk IDs the store holds, by document."""
        stored: dict[str, set[str]] = {}
        for chunk in await self._store.list_chunks(index):
            stored.setdefault(chunk.doc_id, set()).add(chunk.chunk_id)
        return stored

    async def _delete(self, index: str, doc_ids: Sequence[str]) -> None:
        for doc_id in doc_ids:
            await self._store.delete_doc(index, doc_id)
            if self._keyword is not None:
                await self._keyword.delete_doc(index, doc_id)

    async def _ingest_batch(
        self,
        index: str,
        batch: Sequence[Document],
        stored: Mapping[str, set[str]],
        origins: Mapping[str, Origin],
        report: IngestReport,
    ) -> None:
        """Store and save the documents of one batch that need it."""
        split: dict[str, list[Chunk]] = {}
        for doc in batch:
            if doc.doc_id in split:
                raise ValueError(f"document {doc.doc_id!r} appears twice in one batch")
            split[doc.doc_id] = list(self._chunker.split(doc))
        known = {} if self._manifest is None else await self._manifest.entries(index)
        entries: dict[str, ManifestEntry] = {}
        changed: list[str] = []
        for doc_id, chunks in split.items():
            if self._manifest is None:
                changed.append(doc_id)
                continue
            origin = origins.get(doc_id, Origin("", doc_id, False))
            entry = ManifestEntry(
                doc_id, origin.source, origin.file_id, _fingerprint(chunks), origin.named
            )
            entries[doc_id] = entry
            before = known.get(doc_id)
            same = before is not None and before.fingerprint == entry.fingerprint
            if not same or stored.get(doc_id, set()) != {c.chunk_id for c in chunks}:
                changed.append(doc_id)
        written = [chunk for doc_id in changed for chunk in split[doc_id]]
        # Everything that can fail on the content happens before anything is deleted.
        vectors = await self._embedder.embed_documents([c.embed_text for c in written])
        if self._manifest is not None:
            await self._manifest.forget(index, changed)
        await self._delete(index, changed)
        if written:
            await self._store.upsert(index, written, vectors, embedder=self._embedder.fingerprint)
            if self._keyword is not None:
                await self._keyword.upsert(index, written)
        await self._store.save()
        if self._manifest is not None:
            await self._manifest.record(index, list(entries.values()))
        report.chunks += len(written)
        report.updated += len(changed)
        report.unchanged += len(split) - len(changed)
