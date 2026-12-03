"""Text analysis for the keyword index: how text becomes the terms BM25 counts.

Case-folded Unicode words (letters, digits and underscores), nothing else: no stemming and no
stop-word removal. The same function is used for chunks and for queries, and the BM25 oracle test
feeds the oracle the same tokens, so only the scoring is compared.
"""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"\w+")


def analyze(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold())
