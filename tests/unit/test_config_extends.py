"""``extends:`` lets an experiment config change only what the experiment varies (design 7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.config import AppConfig, ConfigError, load_config

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_a_child_changes_only_what_it_names(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", "collection: a\nchunker: { max_tokens: 300, min_tokens: 50 }\n")
    child = write(tmp_path / "x" / "c.yaml", "extends: ../base.yaml\nchunker: { type: fixed }\n")
    config = load_config(child)
    assert (config.collection, config.chunker.type) == ("a", "fixed")
    assert (config.chunker.max_tokens, config.chunker.min_tokens) == (300, 50)


def test_lists_are_replaced_and_a_chain_of_parents_applies_in_order(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "collection: a\nindex_version: a\nloaders: [{ type: markdown }]\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\ncollection: b\n")
    child = write(tmp_path / "c.yaml", "extends: b.yaml\nloaders: [{ type: pdf }]\n")
    config = load_config(child)
    assert (config.collection, config.index_version) == ("b", "a")
    assert [loader.type for loader in config.loaders] == ["pdf"]


@pytest.mark.parametrize(
    ("files", "match"),
    [
        ({"c.yaml": "extends: gone.yaml\n"}, r"not found.*gone\.yaml"),
        ({"c.yaml": "extends: d.yaml\n", "d.yaml": "extends: c.yaml\n"}, "extends itself"),
        ({"c.yaml": "extends: [a]\n"}, "extends"),
        (
            {"c.yaml": "extends: p.yaml\n", "p.yaml": "llm: { api_key: x }\n"},
            r"Secret 'llm\.api_key'.*p\.yaml",
        ),
    ],
)
def test_broken_extends_are_reported(tmp_path: Path, files: dict[str, str], match: str) -> None:
    for name, text in files.items():
        write(tmp_path / name, text)
    with pytest.raises(ConfigError, match=match):
        load_config(tmp_path / "c.yaml")


def test_the_default_retrieval_is_hybrid_and_sources_are_checked() -> None:
    assert AppConfig().retrieval.sources == ("bm25", "dense")
    for bad in ([], ["dense", "dense"], ["sparse"]):
        with pytest.raises(ValueError, match="sources"):
            AppConfig(retrieval={"sources": bad})


@pytest.mark.parametrize(("name", "source"), [("b0-bm25", "bm25"), ("b1-dense", "dense")])
def test_the_bench_configs_differ_from_base_only_in_retrieval_and_chunker(
    name: str, source: str
) -> None:
    base = load_config(ROOT / "configs" / "base.yaml").model_dump()
    bench = load_config(ROOT / "configs" / "bench" / f"{name}.yaml").model_dump()
    assert bench["retrieval"]["sources"] == (source,)
    assert bench["chunker"]["type"] == "fixed"  # structure-aware chunks enter the ladder at B4
    bench["retrieval"]["sources"] = base["retrieval"]["sources"]
    bench["chunker"]["type"] = base["chunker"]["type"]
    assert bench == base


@pytest.mark.parametrize("analyzer", ["plain", "english"])
def test_the_analyzer_bench_configs_are_b0_with_that_analyzer(analyzer: str) -> None:
    bench = ROOT / "configs" / "bench"
    b0 = load_config(bench / "b0-bm25.yaml").model_dump()
    variant = load_config(bench / f"b0-bm25-{analyzer}.yaml").model_dump()
    assert variant["keyword_index"]["analyzer"] == analyzer
    variant["keyword_index"]["analyzer"] = b0["keyword_index"]["analyzer"]
    assert variant == b0


def test_b2_is_hybrid_over_the_same_chunks_with_the_evaluation_depth_per_source() -> None:
    base = load_config(ROOT / "configs" / "base.yaml").model_dump()
    b2 = load_config(ROOT / "configs" / "bench" / "b2-hybrid.yaml").model_dump()
    assert b2["retrieval"]["sources"] == ("bm25", "dense")
    assert b2["retrieval"]["fusion"] == {"type": "rrf", "k": 60}
    assert b2["retrieval"]["per_source_k"] == 200
    assert b2["chunker"]["type"] == "fixed"
    b2["retrieval"]["per_source_k"] = base["retrieval"]["per_source_k"]
    b2["chunker"]["type"] = base["chunker"]["type"]
    assert b2 == base
