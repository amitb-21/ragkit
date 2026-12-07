"""Context assembly (design 12.1): number the best chunks, keep them within a token budget and
put them into the versioned answer prompt."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragkit.generate.prompts import load_template
from ragkit.models import Chunk, Message, ScoredChunk, Turn
from ragkit.ports import Tokenizer

_log = logging.getLogger(__name__)

_SOURCES_TAG = re.compile(r"<\s*(/?)\s*sources\s*>", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"\{(sources|question)\}")
_CITATION_MARK = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


@dataclass(frozen=True)
class BuiltPrompt:
    messages: tuple[Message, ...]
    sources: tuple[ScoredChunk, ...]  # sources[0] is the one the model sees as [1]
    context_tokens: int
    dropped: int  # chunks left out to stay within the token budget
    version: str


def source_header(chunk: Chunk) -> str:
    """``title > heading > subheading``. Chunks carry the title only in their embed text, which
    the chunkers build as header, blank line, text."""
    suffix = f"\n\n{chunk.text}"
    if chunk.embed_text.endswith(suffix):
        return chunk.embed_text.removesuffix(suffix)
    return " > ".join(chunk.heading_path)


def source_title(chunk: Chunk) -> str:
    """The document title: the header without the section path."""
    header, section = source_header(chunk), " > ".join(chunk.heading_path)
    if not section:
        return header
    return header.removesuffix(f" > {section}") if header.endswith(f" > {section}") else ""


def contain_source_text(text: str) -> str:
    """Source text must not be able to close the source block and pose as instructions."""
    return _SOURCES_TAG.sub(r"(\1sources)", text)


def _format_source(number: int, chunk: Chunk) -> str:
    header = contain_source_text(" ".join(source_header(chunk).split()))
    label = f"[{number}] ({header})" if header else f"[{number}]"
    return f"{label} {contain_source_text(chunk.text)}"


class PromptBuilder:
    """``tokenizer`` measures the budget; it need not be the LLM's own, so the count is close
    rather than exact."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        version: str = "answer_v1",
        context_chunks: int = 5,
        context_max_tokens: int = 3000,
        max_chunks_per_doc: int | None = None,
    ) -> None:
        if context_chunks <= 0 or context_max_tokens <= 0:
            raise ValueError("context_chunks and context_max_tokens must be positive")
        if max_chunks_per_doc is not None and max_chunks_per_doc <= 0:
            raise ValueError(f"max_chunks_per_doc must be positive, got {max_chunks_per_doc}")
        self._tokenizer = tokenizer
        self._template = load_template(version)
        self._context_chunks = context_chunks
        self._max_tokens = context_max_tokens
        self.max_chunks_per_doc = max_chunks_per_doc  # None: no cap

    @property
    def version(self) -> str:
        return self._template.version

    @staticmethod
    def _earlier(history: Sequence[Turn]) -> str:
        """The earlier turns as context for reading the question, never as a source: their citation
        numbers are removed, since [1] now means a different chunk."""
        lines = ["Earlier in this conversation (context for the question, not a source):"]
        for turn in history:
            answer = " ".join(_CITATION_MARK.sub("", turn.answer).split())
            lines.append(f"User: {contain_source_text(' '.join(turn.question.split()))}")
            lines.append(f"Assistant: {contain_source_text(answer)}")
        return "\n".join(lines)

    def _within_cap(self, ranked: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        cap = self.max_chunks_per_doc
        if cap is None:
            return list(ranked)
        taken: dict[str, int] = {}
        kept: list[ScoredChunk] = []
        for scored in ranked:
            doc = scored.chunk.doc_id
            if taken.get(doc, 0) < cap:
                taken[doc] = taken.get(doc, 0) + 1
                kept.append(scored)
        return kept

    def build(
        self, question: str, ranked: Sequence[ScoredChunk], history: Sequence[Turn] = ()
    ) -> BuiltPrompt:
        """``history`` is shown before the question and never cited. ``ranked`` is best first;
        the budget cuts from the bottom of the ranking, and the best chunk is always kept, so
        that retrieved evidence never turns into an empty context. With ``max_chunks_per_doc``, a
        document's chunks beyond that many are passed over (the ranking itself is untouched), so
        the next documents' chunks take their places."""
        candidates = self._within_cap(ranked)[: self._context_chunks]
        entries: list[str] = []
        used = 0
        for number, scored in enumerate(candidates, start=1):
            entry = _format_source(number, scored.chunk)
            tokens = self._tokenizer.count(entry)
            if used + tokens > self._max_tokens:
                if entries:
                    break
                _log.warning(
                    "the best chunk alone has %d tokens, over context_max_tokens (%d); keeping it",
                    tokens,
                    self._max_tokens,
                )
            entries.append(entry)
            used += tokens
        values = {"sources": "\n".join(entries), "question": question}
        # One pass, so a brace in a source or in the question is never expanded.
        user = _PLACEHOLDER.sub(lambda match: values[match[1]], self._template.user)
        if history:
            user = f"{self._earlier(history)}\n\n{user}"
        return BuiltPrompt(
            messages=(Message("system", self._template.system), Message("user", user)),
            sources=tuple(candidates[: len(entries)]),
            context_tokens=used,
            dropped=len(candidates) - len(entries),
            version=self.version,
        )
