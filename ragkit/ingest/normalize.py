"""Text normalisation applied before hashing, so cosmetic changes do not trigger re-embedding.

NFC Unicode, LF line endings, unusual spaces become plain spaces, no trailing whitespace, at most
one blank line in a row, no leading or trailing blank lines. Interior spaces and indentation are
kept (they matter in code).

Code points are listed as numbers so this file stays plain ASCII.
"""

from __future__ import annotations

import unicodedata

# No-break space, ogham space, en/em/thin/hair spaces, narrow no-break space, medium math space,
# ideographic space.
_SPACE_CODEPOINTS = (0x00A0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000)
# Vertical tab, form feed, next line, line separator, paragraph separator.
_LINE_BREAK_CODEPOINTS = (0x0B, 0x0C, 0x85, 0x2028, 0x2029)
_BOM = 0xFEFF

_TRANSLATE: dict[int, str | None] = {
    **dict.fromkeys(_SPACE_CODEPOINTS, " "),
    **dict.fromkeys(_LINE_BREAK_CODEPOINTS, "\n"),
    _BOM: None,
}


def normalize_chars(text: str) -> str:
    """Character-level step only: spaces, line endings, BOM, NFC. Keeps every line as it is."""
    text = text.translate(_TRANSLATE).replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def normalize_text(text: str) -> str:
    """Full normalisation: ``normalize_chars`` plus per-line and blank-line tidying."""
    lines: list[str] = []
    blank_run = 0
    for line in normalize_chars(text).split("\n"):
        line = line.rstrip(" \t")
        if line:
            blank_run = 0
        else:
            blank_run += 1
            if blank_run > 1 or not lines:
                continue
        lines.append(line)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)
