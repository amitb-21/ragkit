"""Markdown loader: headings become sections, blank-line-separated units become blocks.

Supported: ATX headings, fenced code, pipe tables, bullet and numbered lists (nested items and
continuation lines), paragraphs, YAML front matter (moved to metadata). Not supported: setext
headings, indented code, HTML blocks (they read as paragraphs).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import yaml

from ragkit.ingest.loaders._common import (
    Event,
    Heading,
    doc_id_for,
    has_extension,
    make_document,
    read_text,
    sections_from_events,
)
from ragkit.ingest.normalize import normalize_chars
from ragkit.models import Block, Document
from ragkit.registry import register

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_BULLET = re.compile(r"^ {0,3}(?:[-*+]|\d{1,9}[.)])[ \t]+\S")
_PARAGRAPH_INTERRUPT = re.compile(r"^ {0,3}(?:[-*+]|1[.)])[ \t]+\S")
_TABLE_SEPARATOR = re.compile(
    r"^ {0,3}\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)*\|?[ \t]*$"
)
_SPACE_RUN = re.compile(r"(?<=\S)[ \t]+")


def _is_separator(line: str) -> bool:
    return "|" in line and _TABLE_SEPARATOR.match(line) is not None


def _closes_fence(line: str, marker: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= len(marker) and set(stripped) == {marker[0]}


def _split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    lines = text.split("\n")
    if lines[0].rstrip() != "---":
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].rstrip() in ("---", "..."):
            try:
                data = yaml.safe_load("\n".join(lines[1:index]))
            except yaml.YAMLError:
                return {}, text
            if not isinstance(data, dict):
                return {}, text
            return {str(k): v for k, v in data.items()}, "\n".join(lines[index + 1 :])
    return {}, text


def _normalize_markdown_lines(text: str) -> str:
    """Tidy lines outside code fences; keep code fences exactly as written.

    Outside fences: space runs collapse, table separator rows are canonicalised and blank-line
    runs collapse to one. Inside fences every line is kept (only trailing spaces are dropped), so
    code blocks stay intact. Leading and trailing blank lines are removed.
    """
    out: list[str] = []
    marker = ""
    blank_run = 0
    for line in text.split("\n"):
        line = line.rstrip(" \t")
        if marker:
            out.append(line)
            if _closes_fence(line, marker):
                marker = ""
            continue
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
        else:
            line = _SPACE_RUN.sub(" ", line)
            if _is_separator(line):
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                canonical = [
                    (":" if c.startswith(":") else "") + "---" + (":" if c.endswith(":") else "")
                    for c in cells
                ]
                line = "| " + " | ".join(canonical) + " |"
        if line:
            blank_run = 0
        else:
            blank_run += 1
            if blank_run > 1 or not out:
                continue
        out.append(line)
    while out and not out[-1]:
        out.pop()
    return "\n".join(out)


def _scan(body: str) -> list[Event]:
    lines = body.split("\n")
    starts: list[int] = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line) + 1
    count = len(lines)

    def indent(index: int) -> int:
        return len(lines[index]) - len(lines[index].lstrip(" "))

    def is_table_start(index: int) -> bool:
        return (
            "|" in lines[index]
            and bool(lines[index].strip())
            and index + 1 < count
            and _is_separator(lines[index + 1])
        )

    def block(kind: str, first: int, last: int, header: str = "") -> Block:
        start = starts[first] + indent(first)
        end = starts[last] + len(lines[last])
        return Block(kind, start, end, header)  # type: ignore[arg-type]

    events: list[Event] = []
    i = 0
    while i < count:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        fence = _FENCE.match(line)
        heading = _HEADING.match(line)
        if fence:
            marker = fence.group(1)
            j = i + 1
            while j < count and not _closes_fence(lines[j], marker):
                j += 1
            last = min(j, count - 1)
            events.append(block("code", i, last))
            i = last + 1
        elif heading:
            events.append(
                Heading(len(heading.group(1)), heading.group(2).strip(), starts[i] + indent(i))
            )
            i += 1
        elif is_table_start(i):
            j = i + 2
            while j < count and lines[j].strip() and "|" in lines[j]:
                j += 1
            events.append(block("table", i, j - 1, header=lines[i].strip()))
            i = j
        elif _BULLET.match(line):
            j = i + 1
            while j < count:
                current = lines[j]
                if not current.strip():
                    k = j + 1
                    while k < count and not lines[k].strip():
                        k += 1
                    if k < count and (_BULLET.match(lines[k]) or lines[k].startswith(" ")):
                        j = k
                        continue
                    break
                if _HEADING.match(current) or _FENCE.match(current) or is_table_start(j):
                    break
                j += 1
            last = j - 1
            while not lines[last].strip():
                last -= 1
            events.append(block("list", i, last))
            i = last + 1
        else:
            j = i + 1
            while (
                j < count
                and lines[j].strip()
                and not _HEADING.match(lines[j])
                and not _FENCE.match(lines[j])
                and not _PARAGRAPH_INTERRUPT.match(lines[j])
                and not is_table_start(j)
            ):
                j += 1
            events.append(block("paragraph", i, j - 1))
            i = j
    return events


@register("loader", "markdown")
class MarkdownLoader:
    _EXTENSIONS = (".md", ".markdown", ".mdown", ".mkd")

    def can_load(self, path: str, mime: str | None) -> bool:
        return has_extension(path, self._EXTENSIONS) or mime == "text/markdown"

    def load(self, path: str) -> Iterable[Document]:
        doc_id = doc_id_for(path)
        front, body = _split_front_matter(normalize_chars(read_text(path)))
        body = _normalize_markdown_lines(body)
        events = _scan(body)

        front_title = front.pop("title", None)
        title = str(front_title).strip() if front_title is not None else ""
        skip_first_h1 = False
        if not title:
            first = next((e for e in events if isinstance(e, Heading)), None)
            if first is not None and first.level == 1:
                title = first.text
                skip_first_h1 = True

        metadata = {**front, "source": doc_id, "format": "markdown"}
        sections = sections_from_events(body, events, skip_first_h1=skip_first_h1)
        yield make_document(doc_id, body, title, metadata, sections)
