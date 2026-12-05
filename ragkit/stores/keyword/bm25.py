"""BM25 keyword index: an inverted index kept in memory, written from scratch.

For a query term ``t`` and a chunk ``d`` (``tf`` = occurrences of ``t`` in ``d``, ``dl`` = tokens in
``d``, ``avgdl`` = average ``dl`` over the index, ``N`` chunks, ``n`` of them containing ``t``)::

    idf(t)      = ln(1 + (N - n + 0.5) / (n + 0.5))                  # Lucene's form, never negative
    score(d, q) = sum over query terms t of
                  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

``k1`` sets how fast repeated occurrences saturate; ``b`` how strongly long chunks are penalised
(0: not at all, 1: fully). A term repeated in the query counts once per repetition. The defaults
k1 = 0.9, b = 0.4 are the ones BEIR-style BM25 baselines (Pyserini) use, so a SciFact run can be
compared with published numbers. Statistics cover the whole index, never just the filtered part.
The text indexed is ``chunk.embed_text`` (title and heading path, then the chunk), so titles count.
"""

from __future__ import annotations

import heapq
import math
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ragkit.models import Chunk, Filter, ScoredChunk
from ragkit.registry import register
from ragkit.stores.filters import is_unrestricted, matches
from ragkit.stores.keyword.analysis import ANALYZERS


@dataclass
class _Doc:
    chunk: Chunk
    length: int
    terms: Counter[str]


@dataclass
class _State:
    """One index: documents, postings (term -> {document number -> tf}) and lengths."""

    docs: dict[int, _Doc]
    by_chunk: dict[str, int]
    by_doc: dict[str, set[int]]
    postings: dict[str, dict[int, int]]
    total_length: int = 0
    next_number: int = 0


def _empty_state() -> _State:
    return _State(docs={}, by_chunk={}, by_doc={}, postings={})


@register("keyword_index", "bm25")
class Bm25Index:
    def __init__(self, k1: float = 0.9, b: float = 0.4, analyzer: str = "plain") -> None:
        if k1 < 0:
            raise ValueError(f"k1 must not be negative, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be between 0 and 1, got {b}")
        if analyzer not in ANALYZERS:
            known = ", ".join(sorted(ANALYZERS))
            raise ValueError(f"unknown analyzer {analyzer!r}; available: {known}")
        self._analyze = ANALYZERS[analyzer]
        self.k1 = k1
        self.b = b
        self._indexes: dict[str, _State] = {}
        self._lock = threading.RLock()

    # --- the port -------------------------------------------------------------------------

    async def upsert(self, index: str, chunks: Sequence[Chunk]) -> None:
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk_id in one upsert")
        if not chunks:
            return
        with self._lock:
            state = self._indexes.setdefault(index, _empty_state())
            for chunk in chunks:
                existing = state.by_chunk.get(chunk.chunk_id)
                if existing is not None:
                    self._remove(state, existing)
                self._add(state, chunk)

    async def delete_doc(self, index: str, doc_id: str) -> None:
        with self._lock:
            state = self._indexes.get(index)
            if state is None:
                return
            for number in list(state.by_doc.get(doc_id, ())):
                self._remove(state, number)

    async def search(
        self, index: str, text: str, k: int, flt: Filter | None = None
    ) -> list[ScoredChunk]:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        with self._lock:
            state = self._indexes.get(index)
            terms = self._analyze(text)
            if state is None or not state.docs or not terms:
                return []
            n_docs = len(state.docs)
            avg_length = state.total_length / n_docs
            scores: dict[int, float] = {}
            for term, repeats in Counter(terms).items():
                posting = state.postings.get(term)
                if not posting:
                    continue
                df = len(posting)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                for number, tf in posting.items():
                    length = state.docs[number].length
                    norm = (
                        self.k1 * (1 - self.b + self.b * length / avg_length) if avg_length else 0
                    )
                    scores[number] = scores.get(number, 0.0) + (
                        repeats * idf * tf * (self.k1 + 1) / (tf + norm)
                    )
            if not is_unrestricted(flt):
                scores = {
                    n: s for n, s in scores.items() if matches(state.docs[n].chunk.metadata, flt)
                }
            # Best score first; equal scores keep insertion order (a replaced chunk counts as new).
            best = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
            return [ScoredChunk(state.docs[n].chunk, score, "keyword") for n, score in best]

    # --- statistics -----------------------------------------------------------------------

    def stats(self, index: str) -> dict[str, float | int]:
        """Number of chunks, their average length in tokens, and the number of distinct terms."""
        with self._lock:
            state = self._indexes.get(index)
            if state is None or not state.docs:
                return {"documents": 0, "average_length": 0.0, "terms": 0}
            return {
                "documents": len(state.docs),
                "average_length": state.total_length / len(state.docs),
                "terms": len(state.postings),
            }

    # --- internals ------------------------------------------------------------------------

    def _add(self, state: _State, chunk: Chunk) -> None:
        tokens = self._analyze(chunk.embed_text)
        number = state.next_number
        state.next_number += 1
        counts = Counter(tokens)
        state.docs[number] = _Doc(chunk, len(tokens), counts)
        state.by_chunk[chunk.chunk_id] = number
        state.by_doc.setdefault(chunk.doc_id, set()).add(number)
        for term, tf in counts.items():
            state.postings.setdefault(term, {})[number] = tf
        state.total_length += len(tokens)

    @staticmethod
    def _remove(state: _State, number: int) -> None:
        doc = state.docs.pop(number)
        del state.by_chunk[doc.chunk.chunk_id]
        siblings = state.by_doc[doc.chunk.doc_id]
        siblings.discard(number)
        if not siblings:
            del state.by_doc[doc.chunk.doc_id]
        for term in doc.terms:
            posting = state.postings[term]
            del posting[number]
            if not posting:
                del state.postings[term]
        state.total_length -= doc.length
