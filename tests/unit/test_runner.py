"""The experiment runner on the tiny BEIR fixture with the fake embedder (design 13.5)."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from eval.benchmarks.base import freeze_split, load_split
from eval.benchmarks.beir import DATASETS, BeirAdapter
from eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from eval.runner import git_revision, run_benchmark, top_documents
from eval.schema import RunRecord
from ragkit.cli import app
from ragkit.config import AppConfig
from ragkit.models import Chunk, ScoredChunk
from ragkit.stores.lock import IndexLockedError, writer_lock


@pytest.fixture
def adapter(fixtures_dir: Path, tmp_path: Path) -> BeirAdapter:
    made = BeirAdapter("beir-tiny", fixtures_dir / "beir" / "tiny", tmp_path / "splits")
    freeze_split(made.split_path, "beir-tiny", made.query_ids(), source={})
    return made


def config(tmp_path: Path, source: str = "bm25", **changes: Any) -> AppConfig:
    values: dict[str, Any] = {
        "chunker": {
            "type": "fixed",
            "tokenizer": "words",
            "max_tokens": 50,
            "min_tokens": 0,
            "overlap_tokens": 5,
        },
        "embedder": {"type": "fake", "model": "fake", "dim": 64, "cache_path": None},
        "vector_store": {"type": "faiss", "path": str(tmp_path / "idx")},
        "retrieval": {"sources": [source]},
    }
    return AppConfig(**{**values, **changes})


async def run(
    adapter: BeirAdapter, cfg: AppConfig, tmp_path: Path, split: str = "dev", **extra: Any
) -> Any:
    return await run_benchmark(
        adapter,
        cfg,
        split=split,
        config_name="test-config",
        results_dir=tmp_path / "results",
        git_commit="abc123",
        **extra,
    )


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_a_run_writes_per_question_outputs_and_one_results_row(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    cfg = config(tmp_path)
    result = await run(adapter, cfg, tmp_path, split="all")
    (row,) = lines(tmp_path / "results" / "runs.jsonl")
    record = RunRecord.model_validate(row)
    assert record == result.record
    assert record.config_hash == cfg.config_hash()
    assert record.config_name == "test-config"
    assert record.git_commit == "abc123"
    assert (record.benchmark, record.split, record.index_version) == ("beir-tiny", "all", "v1")
    assert record.n_questions == 3
    analyzer = cfg.keyword_index.analyzer
    assert record.model_ids == {"keyword": f"bm25 k1=0.9 b=0.4 analyzer={analyzer}"}
    assert (record.input_tokens, record.output_tokens, record.cost_usd) == (0, 0, 0.0)
    assert sorted(record.metrics) == ["mrr@10", "ndcg@10", "recall@10", "recall@100"]
    for summary in record.metrics.values():
        assert summary.n == 3
        assert 0 <= summary.low <= summary.mean <= summary.high <= 1

    assert result.outputs_path == tmp_path / "results" / record.run_id / "outputs.jsonl"
    outputs = lines(result.outputs_path)
    items = {item.id: item for item in adapter.items("all")}
    assert [o["id"] for o in outputs] == sorted(items)
    for output in outputs:
        ranked = [hit["doc_id"] for hit in output["retrieved"]]
        grades = {span.doc_id: span.relevance for span in items[output["id"]].evidence}
        assert output["metrics"]["ndcg@10"] == pytest.approx(ndcg_at_k(ranked, grades, 10))
        assert output["metrics"]["recall@100"] == pytest.approx(recall_at_k(ranked, grades, 100))
        assert output["metrics"]["mrr@10"] == pytest.approx(reciprocal_rank(ranked, grades, 10))
        assert output["timings_ms"]["retrieval"] >= 0
        assert output["answer"] is None and output["citations"] == []
        assert output["input_tokens"] == output["output_tokens"] == 0
    by_id = {o["id"]: o for o in outputs}
    assert by_id["q2"]["retrieved"][0]["doc_id"] == "d2"
    assert by_id["q2"]["metrics"]["ndcg@10"] == 1.0
    mean = sum(o["metrics"]["ndcg@10"] for o in outputs) / 3
    assert record.metrics["ndcg@10"].mean == pytest.approx(mean)


async def test_titles_are_searchable(adapter: BeirAdapter, tmp_path: Path) -> None:
    result = await run(adapter, config(tmp_path), tmp_path, split="all")
    first = lines(result.outputs_path)[0]  # q1: "medical certificate"; d4 is only a title
    assert first["retrieved"][0]["doc_id"] == "d1"


async def test_a_keyword_run_embeds_nothing_and_writes_no_index(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    result = await run(adapter, config(tmp_path), tmp_path)
    assert result.index_name is None
    assert not (tmp_path / "idx").exists()


async def test_only_the_asked_split_is_run_and_rows_accumulate(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    frozen = load_split(adapter.split_path)
    for split, expected in (("dev", frozen.dev), ("test", frozen.test)):
        result = await run(adapter, config(tmp_path), tmp_path, split=split)
        assert [o["id"] for o in lines(result.outputs_path)] == list(expected)
    again = await run(adapter, config(tmp_path), tmp_path, split="dev")
    rows = lines(tmp_path / "results" / "runs.jsonl")
    assert [r["split"] for r in rows] == ["dev", "test", "dev"]
    assert len({r["run_id"] for r in rows}) == 3
    assert again.record.metrics == RunRecord.model_validate(rows[0]).metrics  # reproducible


async def test_a_dense_run_builds_the_index_once_and_reuses_it(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    cfg = config(tmp_path, "dense")
    first = await run(adapter, cfg, tmp_path)
    assert first.index_built
    assert first.index_name is not None
    assert first.index_name.startswith("bench-beir-tiny-") and first.index_name.endswith("@v1")
    assert first.record.model_ids == {"embedder": "fake-hash-ngram-64"}
    second = await run(adapter, cfg, tmp_path)
    assert not second.index_built
    assert second.index_name == first.index_name
    assert second.record.metrics == first.record.metrics


async def test_a_different_chunker_embedder_or_corpus_gets_its_own_index(
    adapter: BeirAdapter, fixtures_dir: Path, tmp_path: Path
) -> None:
    first = await run(adapter, config(tmp_path, "dense"), tmp_path)
    other_chunks = config(
        tmp_path,
        "dense",
        chunker={
            "type": "fixed",
            "tokenizer": "words",
            "max_tokens": 6,
            "min_tokens": 0,
            "overlap_tokens": 1,
        },
    )
    other_model = config(
        tmp_path, "dense", embedder={"type": "fake", "model": "fake", "dim": 32, "cache_path": None}
    )
    changed = tmp_path / "changed"
    shutil.copytree(fixtures_dir / "beir" / "tiny", changed)
    with open(changed / "corpus.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"_id": "d9", "title": "New", "text": "A new document."}\n')
    results = [
        await run(adapter, other_chunks, tmp_path),
        await run(adapter, other_model, tmp_path),
        await run(
            BeirAdapter("beir-tiny", changed, adapter.split_path.parent),
            config(tmp_path, "dense"),
            tmp_path,
        ),
    ]
    assert all(r.index_built for r in results)
    assert len({first.index_name, *(r.index_name for r in results)}) == 4


async def test_an_index_whose_build_did_not_finish_is_built_again(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    cfg = config(tmp_path, "dense")
    first = await run(adapter, cfg, tmp_path)
    (marker,) = (tmp_path / "idx").glob("*.complete.json")
    marker.unlink()
    second = await run(adapter, cfg, tmp_path)
    assert second.index_built
    assert second.record.metrics == first.record.metrics


async def test_building_an_index_respects_the_writer_lock(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    with writer_lock(tmp_path / "idx"), pytest.raises(IndexLockedError):
        await run(adapter, config(tmp_path, "dense"), tmp_path)
    assert not (tmp_path / "results" / "runs.jsonl").exists()


@pytest.mark.parametrize("source", ["bm25", "dense"])
async def test_all_runs_a_single_retriever_and_says_it_is_only_a_sanity_check(
    adapter: BeirAdapter, tmp_path: Path, source: str
) -> None:
    said: list[str] = []
    cfg = config(tmp_path, source)
    result = await run(adapter, cfg, tmp_path, split="all", progress=said.append)
    assert (result.record.split, result.record.n_questions) == ("all", 3)
    assert any("sanity check" in message for message in said)
    said.clear()
    await run(adapter, cfg, tmp_path, split="dev", progress=said.append)
    assert not any("sanity check" in message for message in said)


async def test_all_is_refused_for_a_pipeline_that_has_no_published_number(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    hybrid = config(tmp_path, retrieval={"sources": ["bm25", "dense"]})
    with pytest.raises(ValueError, match=r"'all'.*sanity check.*single retriever"):
        await run(adapter, hybrid, tmp_path, split="all")
    assert not (tmp_path / "results").exists()


async def test_unsupported_requests_are_refused_before_anything_is_written(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    rewriting = config(tmp_path, retrieval={"query_transform": "hyde", "sources": ["bm25"]})
    with pytest.raises(ValueError, match="query_transform"):
        await run(adapter, rewriting, tmp_path)
    weighted = config(tmp_path, retrieval={"fusion": {"type": "weighted"}})
    with pytest.raises(ValueError, match=r"fusion.*rrf"):
        await run(adapter, weighted, tmp_path)
    with pytest.raises(ValueError, match="split"):
        await run(adapter, config(tmp_path), tmp_path, split="train")
    assert not (tmp_path / "results").exists()


async def test_a_failing_run_leaves_no_row(adapter: BeirAdapter, tmp_path: Path) -> None:
    adapter.split_path.unlink()
    with pytest.raises(ValueError, match="bench prepare"):
        await run(adapter, config(tmp_path), tmp_path)
    assert not (tmp_path / "results" / "runs.jsonl").exists()


def chunk(doc: str, n: int, score: float) -> ScoredChunk:
    return ScoredChunk(Chunk(f"{doc}-{n}", doc, "", "", 0, 1), score, "keyword")


async def test_the_ranking_looks_deep_enough_for_the_wanted_number_of_documents() -> None:
    # three documents; the first has 50 chunks that outrank everything else
    ranking = [chunk("a", n, 100 - n) for n in range(50)] + [chunk("b", 0, 2), chunk("c", 0, 1)]
    asked: list[int] = []

    async def search(k: int) -> list[ScoredChunk]:
        asked.append(k)
        return ranking[:k]

    hits = await top_documents(search, depth=3)
    assert [h.chunk.chunk_id for h in hits] == ["a-0", "b-0", "c-0"]  # each at its best chunk
    assert len(asked) > 1
    assert [h.chunk.doc_id for h in await top_documents(search, depth=1)] == ["a"]
    assert len(await top_documents(search, depth=10)) == 3  # there are no more


def test_git_revision_marks_uncommitted_code(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    assert git_revision(tmp_path) == "unknown"
    git("init", "-q")
    (tmp_path / "code.py").write_text("1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    head = git("rev-parse", "HEAD")
    assert git_revision(tmp_path) == head
    for ignored in ("eval/results/runs.jsonl", "docs/results.md"):  # outputs, not code
        (tmp_path / ignored).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / ignored).write_text("x\n", encoding="utf-8")
    assert git_revision(tmp_path) == head
    (tmp_path / "code.py").write_text("2\n", encoding="utf-8")
    assert git_revision(tmp_path) == f"{head}-dirty"


def test_cli_bench_run_prints_the_metrics(
    fixtures_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    shutil.copytree(fixtures_dir / "beir" / "tiny", data / "beir-scifact")
    splits = tmp_path / "splits"
    made = BeirAdapter("beir-scifact", data / "beir-scifact", splits)
    freeze_split(
        made.split_path, "beir-scifact", made.query_ids(), source=DATASETS["beir-scifact"].source()
    )
    cfg = tmp_path / "mini.yaml"
    cfg.write_text(
        "chunker: { type: fixed, tokenizer: words }\n"
        "retrieval: { sources: [bm25] }\n"
        f"eval: {{ splits_dir: '{splits.as_posix()}' }}\n",
        encoding="utf-8",
    )
    args = ["bench", "run", "beir-scifact", "--config", str(cfg), "--data-dir", str(data)]
    args += ["--results-dir", str(tmp_path / "results")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "split: dev" in result.output  # the default: tune and compare on dev only
    assert "ndcg@10" in result.output and "recall@100" in result.output
    (row,) = lines(tmp_path / "results" / "runs.jsonl")
    assert (row["split"], row["config_name"]) == ("dev", "mini")
    result = CliRunner().invoke(app, [*args[:2], "beir-nope", *args[3:]])
    assert result.exit_code == 1
    assert "unknown benchmark" in result.output


# --- hybrid ---------------------------------------------------------------------------------


def hybrid_config(tmp_path: Path, per_source_k: int = 200) -> AppConfig:
    retrieval = {"sources": ["bm25", "dense"], "per_source_k": per_source_k}
    return config(tmp_path, retrieval=retrieval)


async def test_a_hybrid_run_reuses_the_dense_index_and_fuses_both_rankings(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    dense = await run(adapter, config(tmp_path, "dense"), tmp_path)
    result = await run(adapter, hybrid_config(tmp_path), tmp_path)
    assert (result.index_name, result.index_built) == (dense.index_name, False)
    assert result.record.model_ids == {
        "embedder": "fake-hash-ngram-64",
        "keyword": "bm25 k1=0.9 b=0.4 analyzer=english",
    }
    keyword = await run(adapter, config(tmp_path, "bm25"), tmp_path)
    for fused, a, b in zip(*(lines(r.outputs_path) for r in (result, dense, keyword)), strict=True):
        docs = [hit["doc_id"] for hit in fused["retrieved"]]
        assert len(docs) == len(set(docs))
        assert set(docs) == {h["doc_id"] for o in (a, b) for h in o["retrieved"]}
        # the best fused score is at most that of a chunk ranked first by both
        assert fused["retrieved"][0]["score"] <= 2 / 61 + 1e-12


async def test_a_hybrid_run_takes_per_source_k_from_the_config(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    result = await run(adapter, hybrid_config(tmp_path, per_source_k=1), tmp_path)
    assert result.index_built
    assert all(1 <= len(o["retrieved"]) <= 2 for o in lines(result.outputs_path))


async def test_two_runs_in_the_same_clock_tick_get_different_ids(
    adapter: BeirAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Stopped(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Stopped:
            return cls(2026, 12, 5, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr("eval.runner.datetime", Stopped)
    first = await run(adapter, config(tmp_path), tmp_path)
    second = await run(adapter, config(tmp_path), tmp_path)
    third = await run(adapter, config(tmp_path), tmp_path)
    ids = [r.record.run_id for r in (first, second, third)]
    assert len(set(ids)) == 3
    assert [row["run_id"] for row in lines(tmp_path / "results" / "runs.jsonl")] == ids
    assert all(r.outputs_path.is_file() for r in (first, second, third))


def rerank_config(tmp_path: Path, source: str = "dense", **retrieval: Any) -> AppConfig:
    return config(
        tmp_path,
        source,
        reranker={"type": "fake"},
        retrieval={"sources": [source], "candidates": 3, **retrieval},
    )


async def test_a_reranked_run_orders_documents_by_the_reranker_and_records_both_times(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    plain = await run(adapter, config(tmp_path, "dense"), tmp_path)
    result = await run(adapter, rerank_config(tmp_path), tmp_path)
    assert result.index_built is False  # the reranker does not change the index
    assert result.record.model_ids["reranker"] == "fake"
    assert result.record.config_hash != plain.record.config_hash
    for output in lines(result.outputs_path):
        scores = [hit["score"] for hit in output["retrieved"]]
        assert scores == sorted(scores, reverse=True)
        assert 1 <= len(output["retrieved"]) <= 3  # only the candidates are reranked
        docs = [hit["doc_id"] for hit in output["retrieved"]]
        assert len(docs) == len(set(docs))
        assert output["timings_ms"]["rerank"] >= 0
        assert output["timings_ms"]["retrieval"] >= output["timings_ms"]["rerank"]
    assert "reranker" not in plain.record.model_ids
    assert all("rerank" not in o["timings_ms"] for o in lines(plain.outputs_path))


async def test_the_reranker_only_sees_the_candidates_the_config_asks_for(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    few = await run(adapter, rerank_config(tmp_path, candidates=1), tmp_path)
    assert all(len(o["retrieved"]) == 1 for o in lines(few.outputs_path))


async def test_a_reranked_run_is_not_a_published_number_so_all_is_refused(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="reranker"):
        await run(adapter, rerank_config(tmp_path), tmp_path, split="all")


async def test_all_is_allowed_for_one_reranked_config_the_beir_paper_publishes(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    # BM25's top 100 documents reranked: the paper's "BM25+CE" row
    cfg = rerank_config(tmp_path, "bm25", candidates=100)
    result = await run(adapter, cfg, tmp_path, split="all")
    assert (result.record.split, result.record.n_questions) == ("all", 3)
    assert result.record.model_ids["reranker"] == "fake"


@pytest.mark.parametrize(
    ("source", "candidates"), [("bm25", 40), ("dense", 100)]
)  # fewer candidates, or another first stage: no published number
async def test_all_stays_refused_for_any_other_reranked_config(
    adapter: BeirAdapter, tmp_path: Path, source: str, candidates: int
) -> None:
    with pytest.raises(ValueError, match="reranker"):
        await run(
            adapter, rerank_config(tmp_path, source, candidates=candidates), tmp_path, split="all"
        )


async def test_a_reranked_hybrid_run_works_on_the_fused_candidates(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    cfg = config(
        tmp_path,
        retrieval={"sources": ["bm25", "dense"], "candidates": 4},
        reranker={"type": "fake"},
    )
    result = await run(adapter, cfg, tmp_path)
    assert all(1 <= len(o["retrieved"]) <= 4 for o in lines(result.outputs_path))


async def test_a_run_reports_latency_per_question_with_the_rerank_share(
    adapter: BeirAdapter, tmp_path: Path
) -> None:
    plain = await run(adapter, config(tmp_path, "dense"), tmp_path)
    assert set(plain.latency_ms) == {"retrieval_mean", "retrieval_p50", "retrieval_p95"}
    reranked = await run(adapter, rerank_config(tmp_path), tmp_path)
    assert set(reranked.latency_ms) == {
        "retrieval_mean",
        "retrieval_p50",
        "retrieval_p95",
        "rerank_mean",
    }
    assert 0 <= reranked.latency_ms["rerank_mean"] <= reranked.latency_ms["retrieval_mean"]
    assert reranked.latency_ms["retrieval_p50"] <= reranked.latency_ms["retrieval_p95"]


def test_the_run_command_takes_a_concurrency_and_prints_latency(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    shutil.copytree(fixtures_dir / "beir" / "tiny", data / "beir-scifact")
    splits = tmp_path / "splits"
    made = BeirAdapter("beir-scifact", data / "beir-scifact", splits)
    freeze_split(
        made.split_path, "beir-scifact", made.query_ids(), source=DATASETS["beir-scifact"].source()
    )
    cfg = tmp_path / "mini.yaml"
    cfg.write_text(
        "chunker: { type: fixed, tokenizer: words }\n"
        "retrieval: { sources: [bm25], candidates: 3 }\n"
        "reranker: { type: fake }\n"
        f"eval: {{ splits_dir: '{splits.as_posix()}' }}\n",
        encoding="utf-8",
    )
    args = ["bench", "run", "beir-scifact", "--config", str(cfg), "--data-dir", str(data)]
    args += ["--results-dir", str(tmp_path / "results"), "--concurrency", "1"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "latency per question (ms)" in result.output and "rerank" in result.output
    refused = CliRunner().invoke(app, [*args[:-1], "0"])
    assert refused.exit_code != 0
