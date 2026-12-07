"""Tests for the core data models and the dependency rules on models.py and ports.py."""

from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import pytest

import ragkit.models as models
import ragkit.ports as ports
from ragkit.models import (
    Answer,
    Block,
    Chunk,
    Citation,
    Completion,
    Document,
    Filter,
    Message,
    Query,
    ScoredChunk,
    Section,
    Verification,
)

ROOT = Path(models.__file__).resolve().parent
ALLOWED_THIRD_PARTY = {"numpy"}


def imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("name", ["models.py", "ports.py"])
def test_only_stdlib_typing_and_numpy_are_imported(name: str) -> None:
    allowed = set(sys.stdlib_module_names) | ALLOWED_THIRD_PARTY | {"__future__", "ragkit"}
    assert imported_roots(ROOT / name) <= allowed


def test_models_does_not_import_ports_and_ports_only_imports_models() -> None:
    assert "ragkit" not in imported_roots(ROOT / "models.py")
    ports_ast = ast.parse((ROOT / "ports.py").read_text(encoding="utf-8"))
    modules = {
        node.module
        for node in ast.walk(ports_ast)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ragkit")
    }
    assert modules <= {"ragkit.models"}


def test_ports_contains_only_protocols() -> None:
    for name, value in vars(ports).items():
        if isinstance(value, type) and value.__module__ == ports.__name__:
            assert getattr(value, "_is_protocol", False), f"{name} is not a Protocol"


@pytest.mark.parametrize(
    "cls",
    [
        Block,
        Section,
        Document,
        Chunk,
        ScoredChunk,
        Filter,
        Query,
        Message,
        Completion,
        Citation,
        Verification,
        Answer,
    ],
)
def test_models_are_frozen_dataclasses(cls: type) -> None:
    assert dataclasses.is_dataclass(cls)
    assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]


def test_block_matches_design_8_2() -> None:
    block = Block(kind="table", start=3, end=9)
    assert block.header == ""
    assert [f.name for f in dataclasses.fields(Block)] == ["kind", "start", "end", "header"]


def test_section_can_carry_its_blocks() -> None:
    block = Block("paragraph", 0, 5)
    section = Section(heading_path=("Leave", "Sick"), start=0, end=5, blocks=(block,))
    assert section.blocks == (block,)
    assert Section(("A",), 0, 1).blocks == ()
    assert Section(("A",), 0, 1).heading_start == -1  # no heading line known


def test_document_and_chunk_defaults() -> None:
    doc = Document(doc_id="d", text="hello")
    assert doc.title == ""
    assert doc.sections == ()
    assert doc.metadata == {}
    chunk = Chunk(chunk_id="c", doc_id="d", text="hello", embed_text="d > hello", start=0, end=5)
    assert chunk.heading_path == ()
    assert ScoredChunk(chunk, 0.5, "dense").source == "dense"


def test_query_defaults_are_closed_by_default_for_acl() -> None:
    query = Query(text="q", collection="docs")
    assert query.filter is None
    assert query.principal_groups == frozenset()


def test_new_types_have_the_agreed_fields() -> None:
    def names(cls: type) -> list[str]:
        return [f.name for f in dataclasses.fields(cls)]

    assert names(Message) == ["role", "content"]
    assert names(Completion) == [
        "text",
        "input_tokens",
        "output_tokens",
        "model_id",
        "finish_reason",
    ]
    assert names(Citation) == [
        "n",
        "chunk_id",
        "doc_id",
        "title",
        "section",
        "start",
        "end",
        "supported",
    ]
    assert names(Verification) == ["sentences", "usage", "initial"]
    assert names(Answer) == [
        "status",
        "text",
        "citations",
        "verification",
        "timings_ms",
        "usage",
        "trace_id",
        "standalone_question",
        "top_score",
        "context",
    ]


def test_answer_defaults_describe_an_unverified_answer() -> None:
    answer = Answer(status="not_found")
    assert answer.text == ""
    assert answer.citations == ()
    assert answer.verification is None
    assert answer.timings_ms == {}
    assert Citation(1, "c", "d", "T", "S", 0, 3).supported is None
    assert Verification().sentences == ()


def test_frozen_models_reject_assignment() -> None:
    message = Message("user", "hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        message.content = "changed"  # type: ignore[misc]
