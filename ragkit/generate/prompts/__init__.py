"""Versioned prompt files (design 12.2). A changed prompt is a new file with a new version name,
so that the config hash tells runs with different prompts apart."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_DIRECTORY = Path(__file__).parent


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    system: str
    user: str  # with the placeholders {sources} and {question}


def load_template(version: str) -> PromptTemplate:
    """The prompt in ``<version>.txt``: a ``SYSTEM:`` part followed by a ``USER:`` part."""
    available = sorted(path.stem for path in _DIRECTORY.glob("*.txt"))
    if version not in available:
        raise ValueError(f"unknown prompt version {version!r}; available: {', '.join(available)}")
    text = (_DIRECTORY / f"{version}.txt").read_text(encoding="utf-8")
    head, separator, user = text.partition("\nUSER:\n")
    if not head.startswith("SYSTEM:\n") or not separator:
        raise ValueError(f"prompt {version!r} needs a SYSTEM: part followed by a USER: part")
    return PromptTemplate(version, head.removeprefix("SYSTEM:\n").strip(), user.strip())
