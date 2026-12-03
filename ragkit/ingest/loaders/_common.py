"""Helpers shared by the loaders."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragkit.ids import content_hash
from ragkit.models import Block, Document, Section


@dataclass(frozen=True)
class Heading:
    """A heading seen while scanning a document (not itself a block)."""

    level: int
    text: str
    start: int = -1  # offset of the heading line in the document text


type Event = Heading | Block


def read_text(path: str | Path) -> str:
    """Read a UTF-8 text file (a leading BOM is dropped); a clear error if it is not UTF-8."""
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{path}: not valid UTF-8 text ({exc.reason} at byte {exc.start})"
        ) from exc


def doc_id_for(path: str | Path) -> str:
    """The document ID of a file: its path as given, with forward slashes."""
    return Path(path).as_posix()


def has_extension(path: str, extensions: Sequence[str]) -> bool:
    return Path(path).suffix.lower() in extensions


def jsonable(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata reduced to JSON types (dates become strings) so it hashes and stores cleanly."""
    result: dict[str, Any] = json.loads(json.dumps(dict(metadata), default=str))
    return result


def make_document(
    doc_id: str,
    text: str,
    title: str,
    metadata: Mapping[str, Any],
    sections: Sequence[Section],
) -> Document:
    """Build a Document; its hash covers the (normalised) text, title and ACL."""
    meta = jsonable(metadata)
    digest = content_hash(text, {"title": title, "acl": meta.get("acl")})
    return Document(
        doc_id=doc_id,
        text=text,
        title=title,
        metadata=meta,
        content_hash=digest,
        sections=tuple(sections),
    )


def _with_lead_ins(text: str, blocks: list[Block]) -> tuple[Block, ...]:
    """A list directly after a paragraph that ends with ':' gets that line as its lead-in."""
    result: list[Block] = []
    for index, block in enumerate(blocks):
        if block.kind == "list" and not block.header and index > 0:
            previous = blocks[index - 1]
            if previous.kind == "paragraph":
                previous_text = text[previous.start : previous.end]
                if previous_text.endswith(":"):
                    lead_in = previous_text.split("\n")[-1].strip()
                    block = dataclasses.replace(block, header=lead_in)
        result.append(block)
    return tuple(result)


def sections_from_events(
    text: str, events: Sequence[Event], *, skip_first_h1: bool
) -> list[Section]:
    """Group headings and blocks into sections.

    Each heading starts a new section whose ``heading_path`` is the chain of enclosing headings.
    A section's span runs from its first block to its last block; sections with no blocks are
    dropped. With ``skip_first_h1`` a document-leading level-1 heading is the title: it starts a
    section with an empty path but is not part of any heading path.
    """
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    path: tuple[str, ...] = ()
    blocks: list[Block] = []
    heading_start = -1
    seen_heading = False

    def close() -> None:
        if blocks:
            with_lead_ins = _with_lead_ins(text, blocks)
            sections.append(
                Section(
                    path,
                    with_lead_ins[0].start,
                    with_lead_ins[-1].end,
                    with_lead_ins,
                    heading_start,
                )
            )

    for event in events:
        if isinstance(event, Heading):
            close()
            blocks = []
            is_title = skip_first_h1 and not seen_heading and event.level == 1
            seen_heading = True
            if not is_title:
                while stack and stack[-1][0] >= event.level:
                    stack.pop()
                stack.append((event.level, event.text))
            path = tuple(name for _, name in stack)
            heading_start = event.start
        else:
            blocks.append(event)
    close()
    return sections
