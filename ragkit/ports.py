"""Ports: the Protocols every adapter implements (design section 6.2).

Only the standard library, ``typing``, numpy and ``ragkit.models`` may be imported here. Core
logic depends on these Protocols, never on a concrete adapter.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from ragkit.models import (
    Answer,
    Chunk,
    Completion,
    Condensed,
    Document,
    EmbedderFingerprint,
    Filter,
    Grades,
    ManifestEntry,
    Message,
    Query,
    ScoredChunk,
    Turn,
    Verification,
)


@runtime_checkable
class Loader(Protocol):
    def can_load(self, path: str, mime: str | None) -> bool: ...

    def load(self, path: str) -> Iterable[Document]: ...


@runtime_checkable
class Chunker(Protocol):
    def split(self, doc: Document) -> list[Chunk]: ...


@runtime_checkable
class Tokenizer(Protocol):
    """Counts tokens the way the embedder will, so chunk sizes are real."""

    @property
    def name(self) -> str: ...  # part of chunk IDs, so a different tokenizer gives new IDs

    def offsets(self, text: str) -> list[tuple[int, int]]: ...  # (start, end) char span per token

    def count(self, text: str) -> int: ...  # special tokens such as [CLS]/[SEP] are not counted


@runtime_checkable
class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...  # part of cache keys and index versions

    @property
    def dim(self) -> int: ...

    @property
    def fingerprint(
        self,
    ) -> EmbedderFingerprint: ...  # identity of the vector space (index metadata)

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...  # (n, dim), unit norm

    async def embed_query(self, text: str) -> np.ndarray: ...  # (dim,)


@runtime_checkable
class VectorStore(Protocol):
    # The first upsert binds the index to ``embedder``; a later upsert with a different embedder
    # raises EmbedderMismatchError (re-index). Vectors must have ``embedder.dim`` columns.
    async def upsert(
        self,
        index: str,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        *,
        embedder: EmbedderFingerprint,
    ) -> None: ...

    async def delete_doc(self, index: str, doc_id: str) -> None: ...

    async def search(
        self, index: str, vector: np.ndarray, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]: ...

    async def save(self) -> None: ...  # persist pending changes (a no-op for databases)

    # Counts the saves that changed the index (0 before the first), as the writer's process and
    # every other process see it. A long-running reader compares it with the value it loaded.
    async def generation(self, index: str) -> int: ...

    # Re-read the saved state of the index, which another process may have changed, and swap it in
    # in one step. A no-op for stores that are always current (databases).
    async def refresh(self, index: str) -> None: ...

    # Every chunk of the index, oldest first (used to rebuild an in-memory keyword index).
    async def list_chunks(self, index: str) -> list[Chunk]: ...

    # Before querying: raises EmbedderMismatchError if the index was built with a different
    # embedder. An index that was never built passes.
    async def check_embedder(self, index: str, embedder: EmbedderFingerprint) -> None: ...


@runtime_checkable
class KeywordIndex(Protocol):
    async def upsert(self, index: str, chunks: Sequence[Chunk]) -> None: ...

    async def delete_doc(self, index: str, doc_id: str) -> None: ...

    async def search(
        self, index: str, text: str, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]: ...


@runtime_checkable
class Retriever(Protocol):
    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]: ...


@runtime_checkable
class Reranker(Protocol):
    async def rerank(
        self, question: str, candidates: Sequence[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]: ...


@runtime_checkable
class QueryTransformer(Protocol):
    async def transform(self, question: str) -> list[str]: ...  # one or more search queries


@runtime_checkable
class LLMClient(Protocol):
    @property
    def model_id(self) -> str: ...

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion: ...

    def stream(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> AsyncIterator[str]: ...


@runtime_checkable
class CitationVerifier(Protocol):
    async def verify(self, answer: str, cited: Mapping[int, Chunk]) -> Verification: ...


@runtime_checkable
class Cache(Protocol):
    async def get(self, key: str) -> bytes | None: ...

    async def set(self, key: str, value: bytes, ttl_s: int | None = None) -> None: ...


@runtime_checkable
class Manifest(Protocol):
    """What each index holds, from which source (design 7.4), by document ID."""

    async def entries(self, index: str) -> dict[str, ManifestEntry]: ...
    async def record(self, index: str, entries: Sequence[ManifestEntry]) -> None: ...
    async def forget(self, index: str, doc_ids: Sequence[str]) -> None: ...


class Gradable(Protocol):
    """What a judge needs to know of a benchmark question (``eval.schema.EvalItem`` is one)."""

    @property
    def question(self) -> str: ...
    @property
    def answer(self) -> str: ...  # the reference answer
    @property
    def answerable(self) -> bool: ...


class Judge(Protocol):
    async def grade(self, item: Gradable, answer: Answer) -> Grades: ...


class SessionStore(Protocol):
    """Short-term conversation history, one user per session (design 11.7). A session ID that
    belongs to another user is an error; one that has expired has no history."""

    async def history(self, session_id: str, user_id: str, max_turns: int) -> list[Turn]: ...

    async def append(self, session_id: str, user_id: str, turn: Turn) -> None: ...

    async def delete(self, session_id: str, user_id: str) -> None: ...


class QuestionCondenser(Protocol):
    """Rewrites a follow-up message into a question that makes sense on its own."""

    async def condense(self, history: Sequence[Turn], message: str) -> Condensed: ...
