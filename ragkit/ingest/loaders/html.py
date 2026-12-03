"""HTML loader: main content only, h1-h4 become sections, p/ul/ol/table/pre become blocks.

Boilerplate (navigation, headers, footers, sidebars, scripts, forms) is dropped. The content root
is ``<main>``, ``[role=main]`` or a lone ``<article>``; otherwise the whole ``<body>``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from selectolax.lexbor import LexborHTMLParser, LexborNode

from ragkit.ingest.loaders._common import (
    Event,
    Heading,
    doc_id_for,
    has_extension,
    make_document,
    read_text,
    sections_from_events,
)
from ragkit.ingest.normalize import normalize_text
from ragkit.models import Block, Document
from ragkit.registry import register

_ALWAYS_REMOVED = (
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "iframe",
    "form",
    "nav",
    "aside",
    "footer",
    "button",
    "select",
)
_ROLES_REMOVED = ("navigation", "banner", "contentinfo", "complementary")
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_INLINE = frozenset(
    [
        "a",
        "abbr",
        "b",
        "bdi",
        "bdo",
        "big",
        "cite",
        "code",
        "data",
        "del",
        "dfn",
        "em",
        "font",
        "i",
        "img",
        "ins",
        "kbd",
        "label",
        "mark",
        "q",
        "s",
        "samp",
        "small",
        "span",
        "strike",
        "strong",
        "sub",
        "sup",
        "time",
        "tt",
        "u",
        "var",
        "wbr",
    ]
)


def _collapse(raw: str) -> str:
    return normalize_text(" ".join(raw.split()))


def _text(node: LexborNode) -> str:
    return str(node.text(deep=True, separator="", strip=False))


class _Extractor:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.events: list[Event] = []
        self._length = 0

    def _append(self, piece: str) -> tuple[int, int]:
        if self.parts:
            self._length += 2
        start = self._length
        self.parts.append(piece)
        self._length += len(piece)
        return start, self._length

    def add_block(self, kind: str, text: str, header: str = "") -> None:
        if text:
            start, end = self._append(text)
            self.events.append(Block(kind, start, end, header))  # type: ignore[arg-type]

    def add_heading(self, level: int, raw: str) -> None:
        text = _collapse(raw)
        if text:
            start, _ = self._append(text)
            self.events.append(Heading(level, text, start))

    def list_lines(self, node: LexborNode, depth: int) -> list[str]:
        ordered = node.tag == "ol"
        lines: list[str] = []
        number = 0
        for item in node.iter():
            if item.tag != "li":
                continue
            number += 1
            marker = f"{number}. " if ordered else "- "
            pieces: list[str] = []
            nested: list[str] = []
            for child in item.iter(include_text=True):
                child_tag = child.tag or ""
                if child_tag in ("ul", "ol"):
                    nested.extend(self.list_lines(child, depth + 1))
                elif child_tag == "-text":
                    pieces.append(str(child.text(deep=False)))
                elif not child_tag.startswith("-"):
                    pieces.append(_text(child))
            text = _collapse("".join(pieces))
            if text or nested:
                lines.append(("  " * depth + marker + text).rstrip())
                lines.extend(nested)
        return lines

    def table_rows(self, node: LexborNode) -> list[str]:
        rows: list[str] = []
        for row in node.css("tr"):
            cells = [_collapse(_text(cell)) for cell in row.css("th, td")]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        return rows

    def walk(self, node: LexborNode) -> None:
        pending: list[str] = []

        def flush() -> None:
            text = _collapse("".join(pending))
            pending.clear()
            self.add_block("paragraph", text)

        for child in node.iter(include_text=True):
            tag = child.tag or ""
            if tag == "-text":
                pending.append(str(child.text(deep=False)))
            elif tag.startswith("-"):
                continue
            elif tag in _INLINE:
                pending.append(_text(child))
            else:
                flush()
                if tag in _HEADINGS:
                    self.add_heading(_HEADINGS[tag], _text(child))
                elif tag == "p":
                    self.add_block("paragraph", _collapse(_text(child)))
                elif tag in ("ul", "ol"):
                    self.add_block("list", "\n".join(self.list_lines(child, 0)))
                elif tag == "table":
                    rows = self.table_rows(child)
                    if rows:
                        self.add_block("table", "\n".join(rows), header=rows[0])
                elif tag == "pre":
                    self.add_block("code", normalize_text(_text(child)))
                else:
                    self.walk(child)
        flush()


def _choose_root(tree: LexborHTMLParser) -> tuple[LexborNode | None, bool]:
    """The content root and whether it is the whole body (so headers must be removed too)."""
    main = tree.css_first("main") or tree.css_first('[role="main"]')
    if main is not None:
        return main, False
    articles = tree.css("article")
    if len(articles) == 1:
        return articles[0], False
    return tree.body, True


@register("loader", "html")
class HtmlLoader:
    _EXTENSIONS = (".html", ".htm", ".xhtml")
    _MIMES = ("text/html", "application/xhtml+xml")

    def can_load(self, path: str, mime: str | None) -> bool:
        return has_extension(path, self._EXTENSIONS) or mime in self._MIMES

    def load(self, path: str) -> Iterable[Document]:
        doc_id = doc_id_for(path)
        tree = LexborHTMLParser(read_text(path))
        title_node = tree.css_first("title")
        page_title = _collapse(_text(title_node)) if title_node is not None else ""

        for br in tree.css("br"):
            br.replace_with("\n")
        for selector in (*(f'[role="{role}"]' for role in _ROLES_REMOVED), "[hidden]"):
            for node in tree.css(selector):
                node.decompose()
        tree.strip_tags(list(_ALWAYS_REMOVED))
        root, whole_body = _choose_root(tree)
        if whole_body:
            tree.strip_tags(["header"])

        extractor = _Extractor()
        if root is not None:
            extractor.walk(root)
        text = "\n\n".join(extractor.parts)
        events = extractor.events

        title = page_title
        skip_first_h1 = False
        first = next((e for e in events if isinstance(e, Heading)), None)
        if first is not None and first.level == 1:
            if not title:
                title, skip_first_h1 = first.text, True
            elif first.text.casefold() == title.casefold():
                skip_first_h1 = True

        metadata: dict[str, Any] = {"source": doc_id, "format": "html"}
        sections = sections_from_events(text, events, skip_first_h1=skip_first_h1)
        yield make_document(doc_id, text, title, metadata, sections)
