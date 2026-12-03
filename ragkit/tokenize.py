"""Token counting for chunk sizing.

``words`` counts whitespace-separated words (offline; used by unit tests and ``--tokenizer words``).
Any other name is a HuggingFace tokenizer id or a local ``tokenizer.json`` path, loaded with the
``tokenizers`` library; the first use of an id downloads its small ``tokenizer.json``.
"""

from __future__ import annotations

import re
from pathlib import Path

from tokenizers import Tokenizer as FastTokenizer

from ragkit import registry
from ragkit.ports import Tokenizer

_WORD = re.compile(r"\S+")


@registry.register("tokenizer", "words")
class WordTokenizer:
    """One token per whitespace-separated word."""

    @property
    def name(self) -> str:
        return "words"

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in _WORD.finditer(text)]

    def count(self, text: str) -> int:
        return len(_WORD.findall(text))


def _load_fast(source: str) -> FastTokenizer:
    path = Path(source)
    if path.is_file():
        return FastTokenizer.from_file(str(path))
    return FastTokenizer.from_pretrained(source)


class HFTokenizer:
    """A HuggingFace fast tokenizer (e.g. the embedder's WordPiece tokenizer)."""

    def __init__(self, source: str) -> None:
        try:
            fast = _load_fast(source)
        except Exception as exc:  # network, missing id, bad file: all mean "cannot load"
            raise ValueError(
                f"cannot load tokenizer {source!r}: {exc}. "
                "Use the tokenizer name 'words' to run without downloads."
            ) from exc
        fast.no_truncation()  # models cap input at 512 tokens; sizing must see the real length
        fast.no_padding()
        self._fast = fast
        self._source = source

    @property
    def name(self) -> str:
        return self._source

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoding = self._fast.encode(text, add_special_tokens=False)
        return [(start, end) for start, end in encoding.offsets if end > start]

    def count(self, text: str) -> int:
        return len(self.offsets(text))


_HF_CACHE: dict[str, Tokenizer] = {}


def create_tokenizer(tokenizer: str | Tokenizer) -> Tokenizer:
    """Resolve a tokenizer name (or pass an instance through)."""
    if not isinstance(tokenizer, str):
        return tokenizer
    if tokenizer in registry.available("tokenizer"):
        made: Tokenizer = registry.create("tokenizer", {"type": tokenizer})
        return made
    if tokenizer not in _HF_CACHE:
        _HF_CACHE[tokenizer] = HFTokenizer(tokenizer)
    return _HF_CACHE[tokenizer]
