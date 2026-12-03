"""Structure-aware chunker (design 8.2): pack whole blocks, split only what cannot fit.

Rules, in the order they apply:

1. Small sections (fewer than ``min_tokens``) merge with an adjacent sibling under the same
   parent heading; the merged chunk's text keeps every sub-heading line.
2. Blocks are packed whole into chunks of at most ``max_tokens``; a chunk never starts or ends
   inside a block that fits.
3. Only blocks larger than ``max_tokens`` are split: paragraphs on sentences, lists between
   items (lead-in repeated), tables by rows (header repeated), code at blank lines then lines.
   A single sentence, line, item or row that is still too long is cut at a token boundary.
4. A chunk may start with an overlap taken from the end of the previous chunk (never more than
   ``overlap_tokens``, never across sections).
5. Units that match a ``keep_together`` pattern are never split, up to
   ``keep_together_max_tokens``; larger units split at block boundaries only.

Sizes are measured in tokens of the chunk text; the ``title > heading`` header is not counted.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragkit.ingest.chunkers._common import (
    DEFAULT_KEEP_TOGETHER_MAX_TOKENS,
    build_header,
    make_chunk,
)
from ragkit.ingest.chunkers._text import line_spans, sentence_spans, token_windows
from ragkit.models import Block, Chunk, Document, Section
from ragkit.ports import Tokenizer
from ragkit.registry import register
from ragkit.tokenize import create_tokenizer

_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+")


@dataclass(frozen=True)
class _Piece:
    """A span of the document that goes into a chunk (a block, or part of one)."""

    start: int  # span start in Document.text (may include a heading line)
    end: int
    tokens: int  # including any repeated prefix
    kind: str
    body_start: int  # where the block's own text starts (after any heading line)
    body_tokens: int
    prefix: str = ""  # repeated header/lead-in put before the slice (not part of the source)
    flags: frozenset[str] = frozenset()
    whole: bool = False  # an unsplit block
    keep: bool = False  # belongs to a keep-together unit
    is_tail: bool = False  # overlap taken from the previous chunk
    overlap: int = 0  # tokens of a repeated leading sentence (inside split paragraphs)


@dataclass
class _Atom:
    """What the packer places: it is never split across chunks."""

    pieces: list[_Piece]
    tokens: int
    solo: bool = False  # an oversize keep-together unit: always its own chunk
    flags: frozenset[str] = field(default_factory=frozenset)


class _Ctx:
    """Per-document state: token counts are cached by span."""

    def __init__(self, doc: Document, tokenizer: Tokenizer) -> None:
        self.doc = doc
        self.tok = tokenizer
        self._cache: dict[tuple[int, int], int] = {}

    def tokens(self, start: int, end: int) -> int:
        key = (start, end)
        if key not in self._cache:
            self._cache[key] = self.tok.count(self.doc.text[start:end])
        return self._cache[key]

    def count(self, text: str) -> int:
        return self.tok.count(text)


def _parent(path: tuple[str, ...]) -> tuple[str, ...] | None:
    return path[:-1] if path else None


def _same_parent(group: Sequence[Section], section: Section) -> bool:
    parent = _parent(group[0].heading_path)
    return parent is not None and parent == _parent(section.heading_path)


@register("chunker", "structure-aware")
class StructureAwareChunker:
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
        if not 0 <= min_tokens <= max_tokens:
            raise ValueError(
                f"min_tokens must be between 0 and max_tokens ({max_tokens}), got {min_tokens}"
            )
        if merge_small not in ("siblings", "any"):
            raise ValueError(f"merge_small must be 'siblings' or 'any', got {merge_small!r}")
        if overlap not in ("none", "last_block"):
            raise ValueError(f"overlap must be 'none' or 'last_block', got {overlap!r}")
        if overlap_tokens < 0:
            raise ValueError(f"overlap_tokens must not be negative, got {overlap_tokens}")
        if keep_together_max_tokens < max_tokens:
            raise ValueError(
                f"keep_together_max_tokens ({keep_together_max_tokens}) must be at least "
                f"max_tokens ({max_tokens})"
            )
        patterns: list[re.Pattern[str]] = []
        for pattern in keep_together:
            try:
                patterns.append(re.compile(pattern))
            except re.error as exc:
                raise ValueError(
                    f"keep_together: invalid regular expression {pattern!r}: {exc}"
                ) from exc
        self._max = max_tokens
        self._min = min_tokens
        self._merge_small = merge_small
        self._overlap = overlap
        self._overlap_tokens = overlap_tokens
        self._patterns = patterns
        self._keep_max = keep_together_max_tokens
        self._tok = create_tokenizer(tokenizer)
        self._signature = "|".join(
            [
                "structure-aware",
                self._tok.name,
                f"max={max_tokens}",
                f"min={min_tokens}",
                f"merge={merge_small}",
                f"overlap={overlap}",
                f"ot={overlap_tokens}",
                "kt=" + ";".join(keep_together),
                f"ktmax={keep_together_max_tokens}",
            ]
        )

    # --- public ---------------------------------------------------------------------------

    def split(self, doc: Document) -> list[Chunk]:
        if not doc.sections:
            return []
        ctx = _Ctx(doc, self._tok)
        chunks: list[Chunk] = []
        for group in self._group_sections(ctx):
            chunks.extend(self._chunk_group(ctx, group))
        return chunks

    # --- sections -------------------------------------------------------------------------

    def _group_sections(self, ctx: _Ctx) -> list[list[Section]]:
        sections = ctx.doc.sections
        sizes = [sum(ctx.tokens(b.start, b.end) for b in s.blocks) for s in sections]
        if self._merge_small == "siblings":
            return self._group_small_siblings(sections, sizes)
        return self._group_any(sections, sizes)

    def _group_small_siblings(
        self, sections: Sequence[Section], sizes: Sequence[int]
    ) -> list[list[Section]]:
        """Merge only runs of adjacent sibling sections that are all under ``min_tokens``,
        combining until ``min_tokens`` is reached. Everything else stays on its own."""
        groups: list[list[Section]] = []
        i = 0
        while i < len(sections):
            group = [sections[i]]
            total = sizes[i]
            i += 1
            if total < self._min and _parent(group[0].heading_path) is not None:
                while (
                    total < self._min
                    and i < len(sections)
                    and sizes[i] < self._min
                    and _same_parent(group, sections[i])
                ):
                    group.append(sections[i])
                    total += sizes[i]
                    i += 1
            groups.append(group)
        return groups

    def _group_any(self, sections: Sequence[Section], sizes: Sequence[int]) -> list[list[Section]]:
        """Merge a small section into the previous same-parent section, else into the next."""
        groups: list[list[Section]] = []
        totals: list[int] = []
        for section, size in zip(sections, sizes, strict=True):
            if groups and size < self._min and _same_parent(groups[-1], section):
                groups[-1].append(section)
                totals[-1] += size
            else:
                groups.append([section])
                totals.append(size)
        i = 0
        while i < len(groups) - 1:
            if totals[i] < self._min and _same_parent(groups[i], groups[i + 1][0]):
                groups[i + 1] = groups[i] + groups[i + 1]
                totals[i + 1] += totals[i]
                del groups[i]
                del totals[i]
            else:
                i += 1
        return groups

    def _chunk_group(self, ctx: _Ctx, group: list[Section]) -> list[Chunk]:
        merged = len(group) > 1
        path = group[0].heading_path[:-1] if merged else group[0].heading_path
        header = build_header(ctx.doc.title, path)
        header_tokens = ctx.count(header) if header else 0
        if header_tokens > self._max // 4:
            raise ValueError(
                f"title and heading path {header!r} take {header_tokens} tokens, more than a "
                f"quarter of max_tokens ({self._max}); shorten the headings or raise max_tokens"
            )
        atoms: list[_Atom] = []
        for section in group:
            section_atoms = self._section_atoms(ctx, section)
            if merged and section.heading_start >= 0 and section_atoms:
                self._add_heading_line(ctx, section, section_atoms[0])
            atoms.extend(section_atoms)
        return self._pack(ctx, atoms, path, header)

    def _add_heading_line(self, ctx: _Ctx, section: Section, atom: _Atom) -> None:
        """In a merged chunk, the section's own heading line stays in the text (if it fits)."""
        first = atom.pieces[0]
        if first.start != section.blocks[0].start:
            return
        lead = ctx.tokens(section.heading_start, first.start)
        limit = self._keep_max if atom.solo else self._max
        if atom.tokens + lead > limit:
            return
        atom.pieces[0] = dataclasses.replace(
            first, start=section.heading_start, tokens=first.tokens + lead
        )
        atom.tokens += lead

    # --- atoms: blocks, keep-together units ---------------------------------------------

    def _section_atoms(self, ctx: _Ctx, section: Section) -> list[_Atom]:
        atoms: list[_Atom] = []
        for unit in self._segments(ctx, section.blocks):
            if len(unit) == 1 and not unit[0][1]:
                atoms.extend(self._block_atoms(ctx, unit[0][0], frozenset()))
                continue
            blocks = [block for block, _ in unit]
            total = sum(ctx.tokens(b.start, b.end) for b in blocks)
            if total > self._keep_max:
                for block in blocks:
                    atoms.extend(self._block_atoms(ctx, block, frozenset({"oversize_unit_split"})))
                continue
            pieces = [dataclasses.replace(self._whole(ctx, b), keep=True) for b in blocks]
            if total > self._max:
                atoms.append(_Atom(pieces, total, solo=True, flags=frozenset({"oversize_unit"})))
            else:
                atoms.append(_Atom(pieces, total))
        return atoms

    def _segments(self, ctx: _Ctx, blocks: Sequence[Block]) -> list[list[tuple[Block, bool]]]:
        """Group blocks: a one-item group ``[(block, False)]`` is a plain block; any group
        flagged ``True`` is a keep-together unit (a matching block plus what follows it)."""
        if not self._patterns:
            return [[(b, False)] for b in blocks]
        segments: list[list[tuple[Block, bool]]] = []
        unit: list[tuple[Block, bool]] | None = None
        for block in blocks:
            text = ctx.doc.text[block.start : block.end]
            if any(p.match(text) for p in self._patterns):
                if unit is not None:
                    segments.append(unit)
                unit = [(block, True)]
            elif unit is not None:
                unit.append((block, True))
            else:
                segments.append([(block, False)])
        if unit is not None:
            segments.append(unit)
        return segments

    def _whole(self, ctx: _Ctx, block: Block) -> _Piece:
        tokens = ctx.tokens(block.start, block.end)
        return _Piece(
            start=block.start,
            end=block.end,
            tokens=tokens,
            kind=block.kind,
            body_start=block.start,
            body_tokens=tokens,
            whole=True,
        )

    def _block_atoms(self, ctx: _Ctx, block: Block, extra: frozenset[str]) -> list[_Atom]:
        tokens = ctx.tokens(block.start, block.end)
        if tokens <= self._max:
            pieces = [self._whole(ctx, block)]
        elif block.kind == "paragraph":
            pieces = self._sentence_pieces(ctx, block.start, block.end, self._max, "paragraph")
        elif block.kind == "list":
            pieces = self._split_list(ctx, block)
        elif block.kind == "table":
            pieces = self._split_table(ctx, block)
        else:
            pieces = self._split_code(ctx, block)
        if extra:
            pieces = [dataclasses.replace(p, flags=p.flags | extra) for p in pieces]
        return [_Atom([p], p.tokens) for p in pieces]

    # --- splitting oversize blocks --------------------------------------------------------

    def _piece(
        self,
        ctx: _Ctx,
        start: int,
        end: int,
        kind: str,
        *,
        tokens: int | None = None,
        prefix: str = "",
        prefix_tokens: int = 0,
        flags: frozenset[str] = frozenset(),
        overlap: int = 0,
    ) -> _Piece:
        body = ctx.tokens(start, end) if tokens is None else tokens
        return _Piece(
            start=start,
            end=end,
            tokens=body + prefix_tokens,
            kind=kind,
            body_start=start,
            body_tokens=body,
            prefix=prefix,
            flags=flags | ({"repeated_prefix"} if prefix else frozenset()),
            overlap=overlap,
        )

    def _hard_pieces(
        self,
        ctx: _Ctx,
        start: int,
        end: int,
        limit: int,
        kind: str,
        prefix: str = "",
        prefix_tokens: int = 0,
    ) -> list[_Piece]:
        """Last resort: cut ``text[start:end]`` into windows of at most ``limit`` tokens."""
        text = ctx.doc.text[start:end]
        offsets = ctx.tok.offsets(text)
        if not offsets:
            return []
        attempt = max(1, limit)
        while True:
            windows = token_windows(text, offsets, attempt, 0)
            pieces = [
                self._piece(
                    ctx,
                    start + offsets[a][0],
                    start + offsets[b - 1][1],
                    kind,
                    prefix=prefix,
                    prefix_tokens=prefix_tokens,
                    flags=frozenset({"hard_split"}),
                )
                for a, b in windows
            ]
            if attempt <= 1 or all(p.tokens - prefix_tokens <= limit for p in pieces):
                return pieces
            attempt -= max(1, attempt // 10)  # re-tokenising a cut piece can add tokens

    def _sentence_pieces(
        self, ctx: _Ctx, start: int, end: int, limit: int, kind: str
    ) -> list[_Piece]:
        """Pack sentences into pieces of at most ``limit`` tokens, repeating one sentence."""
        spans = [(start + a, start + b) for a, b in sentence_spans(ctx.doc.text[start:end])]
        sizes = [ctx.tokens(a, b) for a, b in spans]
        pieces: list[_Piece] = []
        i, n = 0, len(spans)
        carried = 0
        while i < n:
            j, total = i, 0
            while j < n and (j == i or total + sizes[j] <= limit):
                total += sizes[j]
                j += 1
            if j == i + 1 and sizes[i] > limit:
                pieces.extend(self._hard_pieces(ctx, spans[i][0], spans[i][1], limit, kind))
                i, carried = j, 0
                continue
            pieces.append(
                self._piece(ctx, spans[i][0], spans[j - 1][1], kind, tokens=total, overlap=carried)
            )
            if j >= n:
                break
            repeat = (
                self._overlap == "last_block"
                and j - 1 > i
                and sizes[j - 1] <= self._overlap_tokens
                and sizes[j - 1] + sizes[j] <= limit
            )
            carried = sizes[j - 1] if repeat else 0
            i = j - 1 if repeat else j
        return pieces

    def _split_list(self, ctx: _Ctx, block: Block) -> list[_Piece]:
        text = ctx.doc.text
        lines = [(s, e) for s, e, blank in line_spans(text, block.start, block.end) if not blank]
        base = len(text[lines[0][0] : lines[0][1]]) - len(text[lines[0][0] : lines[0][1]].lstrip())
        items: list[tuple[int, int]] = []
        for s, e in lines:
            line = text[s:e]
            indent = len(line) - len(line.lstrip())
            if (indent == base and _LIST_MARKER.match(line)) or not items:
                items.append((s, e))
            else:
                items[-1] = (items[-1][0], e)
        prefix = block.header
        prefix_tokens = ctx.count(prefix) if prefix else 0
        budget = self._max - prefix_tokens
        if prefix and budget < self._max // 2:
            prefix, prefix_tokens, budget = "", 0, self._max
        pieces: list[_Piece] = []
        current: list[tuple[int, int]] = []
        current_tokens = 0

        def emit_part() -> None:
            nonlocal current, current_tokens
            if not current:
                return
            later = bool(pieces) and bool(prefix)
            pieces.append(
                self._piece(
                    ctx,
                    current[0][0],
                    current[-1][1],
                    "list",
                    tokens=current_tokens,
                    prefix=prefix if later else "",
                    prefix_tokens=prefix_tokens if later else 0,
                )
            )
            current, current_tokens = [], 0

        for s, e in items:
            tokens = ctx.tokens(s, e)
            if tokens > budget:
                emit_part()
                pieces.extend(self._sentence_pieces(ctx, s, e, budget, "list"))
                continue
            if current and current_tokens + tokens > budget:
                emit_part()
            current.append((s, e))
            current_tokens += tokens
        emit_part()
        return pieces

    def _split_table(self, ctx: _Ctx, block: Block) -> list[_Piece]:
        text = ctx.doc.text
        lines = [(s, e) for s, e, blank in line_spans(text, block.start, block.end) if not blank]
        has_separator = len(lines) > 1 and set(text[lines[1][0] : lines[1][1]]) <= set("|-: \t")
        head_lines = lines[:2] if has_separator else lines[:1]
        rows = lines[len(head_lines) :]
        prefix = "\n".join(text[s:e] for s, e in head_lines)
        prefix_tokens = ctx.count(prefix)
        if not rows or prefix_tokens >= self._max // 2:
            return self._split_lines(ctx, block.start, block.end, self._max, "table")
        budget = self._max - prefix_tokens

        # (start, end, row tokens, hard split?) parts, in order
        parts: list[tuple[int, int, int, bool]] = []
        current: list[tuple[int, int]] = []
        current_tokens = 0

        def emit_rows() -> None:
            nonlocal current, current_tokens
            if current:
                parts.append((current[0][0], current[-1][1], current_tokens, False))
            current, current_tokens = [], 0

        for s, e in rows:
            tokens = ctx.tokens(s, e)
            if tokens > budget:
                emit_rows()
                for cut in self._hard_pieces(ctx, s, e, budget, "table"):
                    parts.append((cut.start, cut.end, cut.tokens, True))
                continue
            if current and current_tokens + tokens > budget:
                emit_rows()
            current.append((s, e))
            current_tokens += tokens
        emit_rows()

        pieces: list[_Piece] = []
        head_end = head_lines[-1][1]
        for index, (s, e, tokens, hard) in enumerate(parts):
            part_flags = frozenset({"hard_split"}) if hard else frozenset()
            if index == 0 and not hard:
                # The first part starts at the table's own header, so it needs no prefix.
                pieces.append(
                    self._piece(
                        ctx,
                        block.start,
                        e,
                        "table",
                        tokens=tokens + prefix_tokens,
                        flags=part_flags,
                    )
                )
                continue
            if index == 0:
                pieces.append(self._piece(ctx, block.start, head_end, "table"))
            pieces.append(
                self._piece(
                    ctx,
                    s,
                    e,
                    "table",
                    tokens=tokens,
                    prefix=prefix,
                    prefix_tokens=prefix_tokens,
                    flags=part_flags,
                )
            )
        return pieces

    def _split_code(self, ctx: _Ctx, block: Block) -> list[_Piece]:
        lines = line_spans(ctx.doc.text, block.start, block.end)
        segments: list[tuple[int, int]] = []
        run: list[tuple[int, int]] = []
        for s, e, blank in lines:
            if blank:
                if run:
                    segments.append((run[0][0], run[-1][1]))
                run = []
            else:
                run.append((s, e))
        if run:
            segments.append((run[0][0], run[-1][1]))

        pieces: list[_Piece] = []
        current: tuple[int, int] | None = None
        current_tokens = 0

        def emit() -> None:
            nonlocal current, current_tokens
            if current is not None:
                pieces.append(
                    self._piece(ctx, current[0], current[1], "code", tokens=current_tokens)
                )
            current, current_tokens = None, 0

        for s, e in segments:
            tokens = ctx.tokens(s, e)
            if tokens > self._max:
                emit()
                pieces.extend(self._split_lines(ctx, s, e, self._max, "code"))
                continue
            if current is not None and current_tokens + tokens > self._max:
                emit()
            current = (current[0] if current else s, e)
            current_tokens += tokens
        emit()
        return pieces

    def _split_lines(self, ctx: _Ctx, start: int, end: int, limit: int, kind: str) -> list[_Piece]:
        """Pack whole lines; a line that is itself over the limit is cut at token boundaries."""
        pieces: list[_Piece] = []
        current: tuple[int, int] | None = None
        current_tokens = 0

        def emit() -> None:
            nonlocal current, current_tokens
            if current is not None:
                pieces.append(self._piece(ctx, current[0], current[1], kind, tokens=current_tokens))
            current, current_tokens = None, 0

        for s, e, blank in line_spans(ctx.doc.text, start, end):
            if blank:
                continue
            tokens = ctx.tokens(s, e)
            if tokens > limit:
                emit()
                pieces.extend(self._hard_pieces(ctx, s, e, limit, kind))
                continue
            if current is not None and current_tokens + tokens > limit:
                emit()
            current = (current[0] if current else s, e)
            current_tokens += tokens
        emit()
        return pieces

    # --- packing -------------------------------------------------------------------------

    def _pack(
        self, ctx: _Ctx, atoms: list[_Atom], path: tuple[str, ...], header: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[_Piece] = []
        current_tokens = 0
        real = 0  # atoms in ``current`` (a leading overlap tail does not count)
        last: _Piece | None = None
        carry: _Piece | None = None  # overlap source from the chunk just closed
        flags: set[str] = set()

        def flush() -> None:
            nonlocal current, current_tokens, real, last, carry, flags
            if real == 0:
                return
            chunks.append(self._emit(ctx, current, path, header, flags))
            carry = last if last is not None and self._can_overlap(last) else None
            current, current_tokens, real, last, flags = [], 0, 0, None, set()

        for atom in atoms:
            if atom.solo:
                flush()
                chunks.append(self._emit(ctx, atom.pieces, path, header, set(atom.flags)))
                carry = None
                continue
            if real > 0 and current_tokens + atom.tokens > self._max:
                flush()
            if real == 0:
                tail = self._tail(ctx, carry, atom.tokens)
                carry = None
                if tail is not None:
                    current, current_tokens = [tail], tail.tokens
            current.extend(atom.pieces)
            current_tokens += atom.tokens
            real += 1
            flags |= atom.flags
            last = atom.pieces[-1] if len(atom.pieces) == 1 else None
        flush()
        return chunks

    @staticmethod
    def _can_overlap(piece: _Piece) -> bool:
        return piece.whole and piece.kind == "paragraph" and not piece.keep and not piece.prefix

    def _tail(self, ctx: _Ctx, piece: _Piece | None, next_tokens: int) -> _Piece | None:
        """The overlap for the next chunk: the whole last paragraph if it is within the budget,
        else its last two sentences, else its last sentence, else nothing."""
        cap = self._overlap_tokens
        if self._overlap == "none" or piece is None or cap <= 0:
            return None
        start, end = piece.body_start, piece.end
        found: tuple[int, int] | None = None
        if piece.body_tokens <= cap:
            found = (start, piece.body_tokens)
        else:
            spans = [(start + a, start + b) for a, b in sentence_spans(ctx.doc.text[start:end])]
            for take in (2, 1):
                if len(spans) >= take:
                    s = spans[-take][0]
                    tokens = ctx.tokens(s, end)
                    if tokens <= cap:
                        found = (s, tokens)
                        break
        if found is None or found[1] + next_tokens > self._max:
            return None
        return _Piece(
            start=found[0],
            end=end,
            tokens=found[1],
            kind="paragraph",
            body_start=found[0],
            body_tokens=found[1],
            is_tail=True,
        )

    def _emit(
        self,
        ctx: _Ctx,
        pieces: Sequence[_Piece],
        path: tuple[str, ...],
        header: str,
        flags: set[str],
    ) -> Chunk:
        doc = ctx.doc
        parts: list[str] = []
        cursor: int | None = None
        for piece in pieces:
            if cursor is not None:
                parts.append(doc.text[cursor : piece.start])
            if piece.prefix:
                parts.append(piece.prefix + "\n")
            parts.append(doc.text[piece.start : piece.end])
            cursor = piece.end
            flags |= piece.flags
        text = "".join(parts)
        first = pieces[0]
        overlap = first.tokens if first.is_tail else first.overlap
        return make_chunk(
            doc,
            signature=self._signature,
            start=first.start,
            end=pieces[-1].end,
            text=text,
            tokens=ctx.count(text),
            heading_path=path,
            header=header,
            flags=flags,
            overlap_tokens=overlap,
        )
