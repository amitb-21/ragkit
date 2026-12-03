"""Tests for the structure-aware chunker: packing, spans, embed text, metadata, ids."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragkit import registry
from ragkit.config import AppConfig
from ragkit.ingest.chunkers.structure_aware import StructureAwareChunker
from ragkit.ingest.loaders.pdf import PdfLoader
from ragkit.models import Chunk, Document
from ragkit.ports import Chunker


def chunker(**kw: object) -> StructureAwareChunker:
    params: dict[str, object] = {"tokenizer": "words", "max_tokens": 400, "min_tokens": 100}
    params.update(kw)
    return StructureAwareChunker(**params)  # type: ignore[arg-type]


def table_md(prefix: str, rows: int = 3) -> str:
    lines = [f"| {prefix}h1 | {prefix}h2 |", "| --- | --- |"]
    lines += [f"| {prefix}a{i} | {prefix}b{i} |" for i in range(1, rows + 1)]
    return "\n".join(lines)  # 5 tokens per line


def sick_leave_doc(load_md: Callable[[str], Document], gen: type) -> Document:
    """The design 8.2 worked example, scaled so that every size is exact (1 token = 1 word)."""
    list_md = "\n".join(f"- i{k} a b c d" for k in range(1, 5))  # 4 items x 6 tokens = 24
    blocks = [
        gen.para("A", 25),  # 250
        gen.para("B", 6),  # 60  (short enough to be repeated whole)
        gen.para("C", 20),  # 200
        gen.para("D", 12),  # 120
        list_md,  # 24
        gen.para("E", 10),  # 100
        table_md("t"),  # 25
        gen.para("F", 15),  # 150
    ]
    text = "# HR Handbook\n\n## Leave Policy\n\n### Sick Leave\n\n" + "\n\n".join(blocks) + "\n"
    return load_md(text)


def test_worked_example_sick_leave_packs_into_three_chunks(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = sick_leave_doc(load_md, gen)
    chunks = chunker().split(doc)

    assert [c.metadata["tokens"] for c in chunks] == [310, 380, 319]
    assert [c.metadata["overlap_tokens"] for c in chunks] == [0, 60, 20]
    assert all(c.heading_path == ("Leave Policy", "Sick Leave") for c in chunks)

    (section,) = doc.sections
    block_ends = {b.end for b in section.blocks}
    assert all(c.end in block_ends for c in chunks), "every chunk ends at a block end"

    # Chunk 2 starts with the previous chunk's last paragraph (60 tokens: short, repeated whole);
    # chunk 3 starts with the last two sentences of paragraph D (it is too long to repeat).
    assert chunks[1].text.startswith("Bs1 ")
    assert chunks[2].text.startswith("Ds11 ")
    assert chunks[0].text.startswith("As1 ")


def test_worked_example_list_and_table_stay_whole(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = sick_leave_doc(load_md, gen)
    chunks = chunker().split(doc)
    (section,) = doc.sections
    for kind in ("list", "table"):
        block = next(b for b in section.blocks if b.kind == kind)
        containing = [c for c in chunks if c.start <= block.start and block.end <= c.end]
        assert len(containing) == 1, kind
        assert doc.text[block.start : block.end] in containing[0].text


def test_a_paragraph_with_an_exception_is_never_split_when_it_fits(
    load_md: Callable[[str], Document], gen: type
) -> None:
    rule = (
        "Sick leave over 2 days needs a medical certificate within 3 days of returning, "
        "unless the employee is hospitalised, in which case the discharge summary is enough."
    )
    text = f"## Leave\n\n{gen.para('A', 4)}\n\n{rule}\n\n{gen.para('B', 3)}\n"
    doc = load_md(text)
    chunks = chunker(max_tokens=60, min_tokens=0, overlap="none").split(doc)
    holders = [c for c in chunks if "unless" in c.text]
    assert len(holders) == 1
    assert rule in holders[0].text
    assert "certificate" in holders[0].text


def test_embed_text_starts_with_title_and_heading_path_but_text_does_not(
    docs_dir: Path, load_md: Callable[[str], Document]
) -> None:
    doc = load_md((docs_dir / "handbook.md").read_text(encoding="utf-8"))
    chunks = chunker(max_tokens=60, min_tokens=0).split(doc)
    assert chunks
    sick = [c for c in chunks if c.heading_path == ("Leave Policy", "Sick Leave")]
    assert sick
    for chunk in sick:
        assert chunk.embed_text.startswith("HR Handbook > Leave Policy > Sick Leave\n\n")
        assert chunk.embed_text.endswith(chunk.text)
        assert not chunk.text.startswith("HR Handbook")
    for chunk in chunks:
        assert chunk.embed_text.endswith(chunk.text)


def test_embed_text_without_a_title_or_path_is_just_the_text(
    load_md: Callable[[str], Document],
) -> None:
    (chunk,) = chunker().split(load_md("Just a paragraph of text.\n"))
    assert chunk.heading_path == ()
    assert chunk.embed_text == chunk.text == "Just a paragraph of text."


def test_title_only_header(load_md: Callable[[str], Document]) -> None:
    (chunk,) = chunker().split(load_md("# My Title\n\nSome body text here.\n"))
    assert chunk.embed_text == "My Title\n\nSome body text here."


def test_chunk_text_is_the_exact_source_slice_and_ids_are_unique(
    docs_dir: Path, load_md: Callable[[str], Document]
) -> None:
    doc = load_md((docs_dir / "handbook.md").read_text(encoding="utf-8"))
    chunks = chunker(max_tokens=40, min_tokens=0).split(doc)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.doc_id == doc.doc_id
        if not c.metadata.get("repeated_prefix"):
            assert c.text == doc.text[c.start : c.end]
        assert c.metadata["tokens"] == len(c.text.split())
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)


def test_chunk_ids_are_stable_and_depend_on_settings(
    docs_dir: Path, load_md: Callable[[str], Document]
) -> None:
    doc = load_md((docs_dir / "handbook.md").read_text(encoding="utf-8"))
    first = chunker().split(doc)
    again = chunker().split(doc)
    assert first == again
    assert [c.chunk_id for c in first] == [c.chunk_id for c in again]
    other = chunker(max_tokens=300).split(doc)
    assert {c.chunk_id for c in first}.isdisjoint({c.chunk_id for c in other})
    other_doc = Document(
        doc_id="other.md",
        text=doc.text,
        title=doc.title,
        metadata=doc.metadata,
        content_hash=doc.content_hash,
        sections=doc.sections,
    )
    moved = chunker().split(other_doc)
    assert {c.chunk_id for c in first}.isdisjoint({c.chunk_id for c in moved})


def test_document_metadata_is_copied_to_chunks_for_filters(
    docs_dir: Path, load_md: Callable[[str], Document]
) -> None:
    doc = load_md((docs_dir / "handbook.md").read_text(encoding="utf-8"))
    chunks = chunker().split(doc)
    assert chunks
    for c in chunks:
        assert c.metadata["acl"] == ["hr", "all-staff"]
        assert c.metadata["owner"] == "HR"
        assert "pages" not in c.metadata


def test_pdf_page_numbers_reach_chunk_metadata(docs_dir: Path) -> None:
    (doc,) = list(PdfLoader().load(str(docs_dir / "split-paragraph.pdf")))
    chunks = chunker(max_tokens=25, min_tokens=0, overlap="none").split(doc)
    assert [c.metadata["pages"] for c in chunks] == [[1], [1, 2], [2, 3]]
    assert "page_count" in chunks[0].metadata
    for c in chunks:
        assert isinstance(c.metadata["pages"], list)


def test_header_longer_than_a_quarter_of_max_tokens_is_an_error(
    load_md: Callable[[str], Document], gen: type
) -> None:
    doc = load_md("# A very long document title indeed\n\n## Another long heading here\n\nBody.\n")
    with pytest.raises(ValueError, match="heading"):
        chunker(max_tokens=20, min_tokens=0).split(doc)


def test_documents_without_sections_give_no_chunks() -> None:
    assert chunker().split(Document(doc_id="d", text="")) == []


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        chunker(max_tokens=0)
    with pytest.raises(ValueError, match="min_tokens"):
        chunker(max_tokens=50, min_tokens=60)
    with pytest.raises(ValueError, match="overlap"):
        chunker(overlap="sentences")
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunker(overlap_tokens=-1)


def test_registered_satisfies_the_port_and_builds_from_config() -> None:
    spec = AppConfig().chunker_spec()
    spec["tokenizer"] = "words"  # the default real tokenizer would need a download
    made = registry.create("chunker", spec)
    assert isinstance(made, StructureAwareChunker)
    assert isinstance(made, Chunker)


def test_returned_objects_are_chunks(load_md: Callable[[str], Document]) -> None:
    chunks = chunker().split(load_md("## A\n\nHello there.\n"))
    assert all(isinstance(c, Chunk) for c in chunks)
