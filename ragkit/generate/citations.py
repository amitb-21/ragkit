"""Reading an answer (design 12.2 and 12.4): its ``[n]`` citations and the abstention reply.
Checking that the cited sources support each sentence comes with the verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass

NOT_FOUND = "NOT_FOUND"

_MARKER = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")  # [2] and also [1, 3]
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)  # argv[0] is not a citation
# The reply begins with NOT_FOUND, possibly quoted or bold. Words after it on the same line mean
# a sentence about something called NOT_FOUND.
_ABSTAINS = re.compile(rf"^[\s\"'`*]*{NOT_FOUND}(?!\w)(?![ \t]+[A-Za-z0-9])")


@dataclass(frozen=True)
class ParsedAnswer:
    not_found: bool
    cited: tuple[int, ...] = ()  # provided sources, in order of first use
    invalid: tuple[int, ...] = ()  # cited numbers that were not provided


def cited_numbers(text: str) -> tuple[int, ...]:
    """Every source number cited outside code, once each, in order of first use."""
    found: dict[int, None] = {}
    for match in _MARKER.finditer(_CODE.sub(" ", text)):
        found.update(dict.fromkeys(int(part) for part in match[1].split(",")))
    return tuple(found)


def parse_answer(text: str, n_sources: int) -> ParsedAnswer:
    """``n_sources`` is how many numbered sources the prompt held."""
    if n_sources < 0:
        raise ValueError(f"n_sources cannot be negative: {n_sources}")
    if _ABSTAINS.match(text):
        return ParsedAnswer(not_found=True)
    numbers = cited_numbers(text)
    return ParsedAnswer(
        not_found=False,
        cited=tuple(n for n in numbers if 1 <= n <= n_sources),
        invalid=tuple(n for n in numbers if not 1 <= n <= n_sources),
    )
