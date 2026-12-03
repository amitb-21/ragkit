"""Fixed-window baseline chunker: token windows over the whole text, ignoring structure."""

from __future__ import annotations

from collections.abc import Sequence

from ragkit.ingest.chunkers._common import DEFAULT_KEEP_TOGETHER_MAX_TOKENS, make_chunk
from ragkit.ingest.chunkers._text import token_windows
from ragkit.models import Chunk, Document
from ragkit.ports import Tokenizer
from ragkit.registry import register
from ragkit.tokenize import create_tokenizer


@register("chunker", "fixed")
class FixedWindowChunker:
    """Windows of ``max_tokens`` tokens, each starting ``max_tokens - overlap_tokens`` after the
    previous one, cut at whitespace so words stay whole. The embedded text is the document
    title plus the chunk (no heading path), so only the *structure* is missing compared with
    the structure-aware chunker. ``min_tokens``, ``merge_small``, ``overlap`` and ``keep_together*``
    are accepted
    (so one config shape drives both chunkers) and ignored.
    """

    def __init__(
        self,
        max_tokens: int = 400,
        min_tokens: int = 100,
        overlap: str = "last_block",
        overlap_tokens: int = 60,
        tokenizer: str | Tokenizer = "BAAI/bge-small-en-v1.5",
        keep_together: Sequence[str] = (),
        keep_together_max_tokens: int = DEFAULT_KEEP_TOGETHER_MAX_TOKENS,
        merge_small: str = "siblings",
    ) -> None:
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        if not 0 <= overlap_tokens < max_tokens:
            raise ValueError(
                f"overlap_tokens must be between 0 and max_tokens - 1, got {overlap_tokens} "
                f"with max_tokens {max_tokens}"
            )
        self._max = max_tokens
        self._overlap = overlap_tokens
        self._tok = create_tokenizer(tokenizer)
        self._signature = f"fixed|{self._tok.name}|max={max_tokens}|ot={overlap_tokens}"

    def split(self, doc: Document) -> list[Chunk]:
        offsets = self._tok.offsets(doc.text)
        if not offsets:
            return []
        chunks: list[Chunk] = []
        for first, last in token_windows(doc.text, offsets, self._max, self._overlap):
            start, end = offsets[first][0], offsets[last - 1][1]
            text = doc.text[start:end]
            chunks.append(
                make_chunk(
                    doc,
                    signature=self._signature,
                    start=start,
                    end=end,
                    text=text,
                    tokens=self._tok.count(text),
                    heading_path=(),
                    header=doc.title,
                )
            )
        return chunks
