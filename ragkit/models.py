"""Core data models (design section 6.1 and 8.2).

Only the standard library and numpy may be imported here. All models are frozen dataclasses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class Block:
    """A paragraph, list, table or code block inside a section (design section 8.2)."""

    kind: Literal["paragraph", "list", "table", "code"]
    start: int  # char offsets into Document.text
    end: int
    header: str = ""  # table header row or list lead-in sentence


@dataclass(frozen=True)
class Section:
    """A heading-delimited part of a document; offsets are chars in ``Document.text``."""

    heading_path: tuple[str, ...]  # ("Install", "On Linux")
    start: int
    end: int
    blocks: Sequence[Block] = ()  # filled by the loaders
    heading_start: int = -1  # offset of the heading line in Document.text, -1 if there is none


@dataclass(frozen=True)
class Document:
    doc_id: str  # stable: path, URL or external ID
    text: str  # normalised plain text
    title: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)  # source, date, acl, ...
    content_hash: str = ""  # sha256 of text + relevant metadata
    sections: Sequence[Section] = ()  # heading structure from the loader


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str  # shown to the LLM
    embed_text: str  # embedded: title + heading path + text
    start: int  # char span in Document.text
    end: int
    heading_path: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str  # "dense" | "keyword" | "rrf" | "rerank"


@dataclass(frozen=True)
class Filter:
    """Conjunctive metadata filter."""

    equals: Mapping[str, Any] = field(default_factory=dict)
    any_of: Mapping[str, Sequence[Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Query:
    text: str
    collection: str
    filter: Filter | None = None
    principal_groups: frozenset[str] = frozenset()  # for access control


@dataclass(frozen=True)
class EmbedderFingerprint:
    """Everything that decides what a vector means: stored with each index, so vectors from a
    different embedder are never mixed with it."""

    model_id: str
    dim: int
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    finish_reason: str  # "stop" | "length" | ...


@dataclass(frozen=True)
class Citation:
    n: int  # the [n] number shown to the LLM
    chunk_id: str
    doc_id: str
    title: str
    section: str  # heading path joined for display
    start: int  # char span in the source document
    end: int
    supported: bool | None = None  # None until the verifier has run


@dataclass(frozen=True)
class Verification:
    # One entry per answer sentence: (text, cited source numbers, supported by those sources).
    sentences: Sequence[tuple[str, tuple[int, ...], bool]] = ()
    # What the check itself used (tokens, cost_usd), when it called a model that charges.
    usage: Mapping[str, float] = field(default_factory=dict)
    # The first answer's sentences when a policy changed the answer (removed some, or asked again);
    # ``sentences`` are then those of the answer returned. None if the answer is what was generated.
    initial: Sequence[tuple[str, tuple[int, ...], bool]] | None = None


@dataclass(frozen=True)
class Answer:
    status: Literal["answered", "not_found"]
    text: str = ""
    citations: Sequence[Citation] = ()
    verification: Verification | None = None
    timings_ms: Mapping[str, float] = field(default_factory=dict)  # per pipeline stage
    usage: Mapping[str, float] = field(default_factory=dict)  # tokens, cost_usd, ...
    trace_id: str = ""
    standalone_question: str = ""  # the follow-up as rewritten for retrieval; empty if it was not
    top_score: float | None = None  # the best reranker score; None if no reranker ran
    context: Sequence[Chunk] = ()  # the chunks shown to the model, [1] first (also if it abstained)


@dataclass(frozen=True)
class Turn:
    """One exchange of a conversation: what the user asked, what the system answered, and which
    chunks that answer cited (design 11.7)."""

    question: str
    answer: str
    cited_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Condensed:
    """A follow-up message as a standalone question, and what producing it cost."""

    text: str
    skipped: bool = False  # the message already stood alone, or there was no history
    cached: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


@dataclass(frozen=True)
class Grades:
    """A judge's grades of one answer (design 13.3)."""

    correctness: int  # 0 wrong, 1 partly, 2 correct
    reason: str = ""
    # (sentence, cited numbers, supported), when the answer came with its sources
    sentences: Sequence[tuple[str, tuple[int, ...], bool]] = ()
    usage: Mapping[str, float] = field(default_factory=dict)
    rule_graded: bool = False  # an abstention: scored without asking the model


@dataclass(frozen=True)
class ManifestEntry:
    """One document of an index, as the manifest knows it."""

    doc_id: str
    source: str  # the file it came from, as an absolute path; "" if not from a file
    file_id: str  # the ID of that file
    fingerprint: str  # of its stored chunks
    named: bool = False  # the ID comes from naming the file, not a folder that holds it
