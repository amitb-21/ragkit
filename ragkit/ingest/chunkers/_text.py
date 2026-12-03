"""Text helpers for the chunkers: sentence boundaries and whitespace-aware token windows."""

from __future__ import annotations

import re
from collections.abc import Sequence

# A full stop, ! or ? (plus closing quotes/brackets) followed by whitespace is a candidate
# boundary; it counts when the next real character is a capital letter or a digit.
# There is no abbreviation handling: "e.g. Section 3" splits (see docs/decisions.md).
_CANDIDATE = re.compile(r"[.!?][\"')\]]*\s+")
_OPENERS = "\"'(["


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the sentences of ``text`` (surrounding whitespace excluded)."""
    start = len(text) - len(text.lstrip())
    spans: list[tuple[int, int]] = []
    length = len(text)
    for match in _CANDIDATE.finditer(text):
        k = match.end()
        while k < length and text[k] in _OPENERS:
            k += 1
        if k < length and (text[k].isupper() or text[k].isdigit()):
            end = match.start() + len(match.group().rstrip())
            if end > start:
                spans.append((start, end))
            start = match.end()
    tail_end = len(text.rstrip())
    if tail_end > start:
        spans.append((start, tail_end))
    return spans


def line_spans(text: str, start: int, end: int) -> list[tuple[int, int, bool]]:
    """``(start, end, is_blank)`` for each line of ``text[start:end]``, as absolute offsets."""
    spans: list[tuple[int, int, bool]] = []
    position = start
    for line in text[start:end].split("\n"):
        spans.append((position, position + len(line), not line.strip()))
        position += len(line) + 1
    return spans


def token_windows(
    text: str, offsets: Sequence[tuple[int, int]], limit: int, overlap: int
) -> list[tuple[int, int]]:
    """Index ranges ``[i, j)`` over ``offsets``: at most ``limit`` tokens each, successive
    windows overlapping by about ``overlap`` tokens, cut at whitespace between tokens when
    possible (so a word is not split), otherwise at the token limit.
    """
    n = len(offsets)

    def is_boundary(k: int) -> bool:
        if k <= 0 or k >= n:
            return True
        return any(c.isspace() for c in text[offsets[k - 1][1] : offsets[k][0]])

    def snap_back(k: int, low: int) -> int:
        for candidate in range(k, low, -1):
            if is_boundary(candidate):
                return candidate
        return k

    windows: list[tuple[int, int]] = []
    i = 0
    while i < n:
        j = snap_back(min(i + limit, n), i)
        windows.append((i, j))
        if j >= n:
            break
        i = snap_back(max(j - overlap, i + 1), i)
    return windows
