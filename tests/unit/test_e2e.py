"""An end-to-end benchmark run: retrieve, answer, score, record (design 13.5), with fakes."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from eval import e2e
from eval.benchmarks import multihop_rag
from eval.benchmarks.multihop_rag import MultiHopRagAdapter, prepare
from eval.schema import RunRecord
from ragkit.cli import app
from ragkit.config import AppConfig, load_config
from ragkit.generate.llm.base import LLMError, MeteredCompletion
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Completion, Message

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "multihop"


def fake_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    target = directory / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / filename, target)
    return target


class Oracle:
    """An LLM that knows the gold answers: it abstains on null questions."""

    model_id = "oracle"

    def __init__(self, adapter: MultiHopRagAdapter, *, cost: float | None = None) -> None:
        self.gold = {i.question: i for i in adapter.items("all")}
        self.calls = 0
        self.cost = cost
        self.fail: dict[str, LLMError] = {}

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion:
        self.calls += 1
        if messages[0].content.startswith("You check whether"):  # the llm-judge verifier
            claims = (
                messages[1].content.split("Sentences:")[1].strip().split("\n\n")[0].splitlines()
            )
            verdicts = json.dumps({"verdicts": [True] * len(claims)})
            return MeteredCompletion(verdicts, 40, 3, "oracle", "stop", cost_usd=self.cost)
        question = messages[1].content.rsplit("Question: ", 1)[1]
        if question in self.fail:
            raise self.fail[question]
        item = self.gold[question]
        text = "NOT_FOUND" if not item.answerable else f"{item.answer} [1]"
        return MeteredCompletion(text, 100, 7, "oracle", "stop", cost_usd=self.cost)

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


@pytest.fixture
def adapter(tmp_path: Path) -> MultiHopRagAdapter:
    prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    return multihop_rag.adapter_for(tmp_path / "data", tmp_path / "splits")


PRICES = (
    ", prices: { oracle: { input_usd_per_mtok: 0.10, cached_input_usd_per_mtok: 0.01,"
    " cache_write_usd_per_mtok: 0.125, output_usd_per_mtok: 0.50 } }"
)


def make_config(tmp_path: Path, extra: str = "", prices: str = "") -> AppConfig:
    path = tmp_path / "cfg.yaml"
    llm = f"base_url: 'http://localhost:11434/v1', model: oracle, use_api_key: false{prices}"
    path.write_text(
        "chunker: { type: fixed, tokenizer: words, max_tokens: 40, min_tokens: 5,"
        " overlap_tokens: 5 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        "retrieval: { sources: [bm25] }\n"
        f"llm: {{ {llm} }}\n" + extra,
        encoding="utf-8",
    )
    return load_config(path)


async def run(
    adapter: MultiHopRagAdapter,
    config: AppConfig,
    llm: Any,
    tmp_path: Path,
    **options: Any,
) -> e2e.E2EResult:
    settings: dict[str, Any] = {
        "split": "all",
        "config_name": "mh",
        "results_dir": tmp_path / "results",
        "git_commit": "abc123",
        "llm": llm,
    }
    return await e2e.run_end_to_end(adapter, config, **{**settings, **options})


def outputs(result: e2e.E2EResult) -> list[dict[str, Any]]:
    lines = result.outputs_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


async def test_a_run_answers_scores_and_records_every_question(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    llm = Oracle(adapter, cost=0.001)
    result = await run(adapter, make_config(tmp_path), llm, tmp_path)
    record = result.record
    assert (record.benchmark, record.split, record.n_questions) == ("multihop-rag", "all", 14)
    # A question that retrieves nothing is not sent to the LLM (it abstains), so is not billed.
    calls = llm.calls
    assert 11 <= calls <= 14
    assert (record.input_tokens, record.output_tokens) == (calls * 100, calls * 7)
    assert record.cost_usd == pytest.approx(calls * 0.001)
    assert record.git_commit == "abc123" and record.model_ids["llm"] == "oracle"
    assert record.config_hash == make_config(tmp_path).config_hash()

    rows = (tmp_path / "results" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert RunRecord.model_validate_json(rows[-1]) == record

    lines = outputs(result)
    assert len(lines) == 14
    first = next(line for line in lines if line["id"] == "multihop-0000")
    assert first["type"] == "inference_query" and first["gold"] == "Acme Corp"
    assert first["answer"] == "Acme Corp [1]" and first["status"] == "answered"
    assert first["citations"] and first["retrieved"]
    assert first["retrieved"][0]["doc_id"] == "https://example.test/harbor"
    assert first["metrics"]["accuracy"] == 1.0 and first["metrics"]["hits@10"] == 1.0
    assert set(first["timings_ms"]) == {"retrieve", "generate"}


async def test_the_overall_and_per_type_metrics_have_intervals(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    result = await run(adapter, make_config(tmp_path), Oracle(adapter), tmp_path)
    metrics = result.record.metrics
    assert metrics["accuracy"].n == 14 and metrics["accuracy"].mean == 1.0
    assert metrics["accuracy/null_query"].n == 3
    assert metrics["accuracy/inference_query"].n == 4
    assert metrics["strict_accuracy"].mean == 1.0
    assert metrics["null_abstained"].n == 3  # only null questions have it
    assert metrics["false_abstention"].n == 11 and metrics["false_abstention"].mean == 0.0
    assert metrics["hits@10"].n == 11  # the official retrieval scores skip null questions
    assert metrics["hits@10/comparison_query"].n == 4
    assert {"hits@4", "map@10", "mrr@10"} <= set(metrics)
    low, high = metrics["accuracy"].low, metrics["accuracy"].high
    assert low <= 1.0 <= high


async def test_a_wrong_answerer_scores_lower_and_the_numbers_follow(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    llm = FakeLLM(default="Zenith Corp [1]")
    result = await run(adapter, make_config(tmp_path), llm, tmp_path)
    metrics = result.record.metrics
    assert metrics["strict_accuracy"].mean < metrics["accuracy"].mean < 1.0  # leniency shows


async def test_each_question_keeps_its_own_retrieved_chunks(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    result = await run(adapter, config, Oracle(adapter), tmp_path, concurrency=8)
    by_question = {line["question"]: line for line in outputs(result)}
    regatta = next(v for q, v in by_question.items() if "regatta" in q)
    assert "https://example.test/sailing" in {r["doc_id"] for r in regatta["retrieved"]}
    rivals = by_question["Which firm warned that the Acme purchase would hurt competition?"]
    assert rivals["retrieved"][0]["doc_id"] == "https://example.test/rivals"


async def test_each_question_records_the_chunks_that_reached_the_prompt(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    result = await run(adapter, make_config(tmp_path), Oracle(adapter), tmp_path)
    answered = [line for line in outputs(result) if line["status"] is not None]
    assert answered
    for line in answered:
        context = line["context"]
        if not line["retrieved"]:  # nothing retrieved: abstained without a prompt
            assert context == []
            continue
        assert 1 <= len(context) <= 5  # context_chunks
        assert [c["n"] for c in context] == list(range(1, len(context) + 1))
        retrieved = [(r["doc_id"], r["chunk_id"]) for r in line["retrieved"]]
        assert [(c["doc_id"], c["chunk_id"]) for c in context] == retrieved[: len(context)]
        assert {c["n"] for c in line["citations"]} <= {c["n"] for c in context}
    # a question that failed has no answer to take the context from
    assert all(line["context"] == [] for line in outputs(result) if line["status"] is None)


async def test_the_best_reranker_score_is_recorded_for_each_question(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    plain = await run(adapter, make_config(tmp_path), Oracle(adapter), tmp_path)
    assert all(line["top_score"] is None for line in outputs(plain))
    config = make_config(tmp_path, "reranker: { type: fake }\n")
    result = await run(adapter, config, Oracle(adapter), tmp_path)
    scored = [line for line in outputs(result) if line["context"]]
    assert scored and all(line["top_score"] >= 0 for line in scored)


async def test_a_verified_run_records_the_verdicts_faithfulness_and_the_checks_cost(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    plain = await run(adapter, make_config(tmp_path), Oracle(adapter, cost=0.001), tmp_path)
    assert all(line["verification"] is None for line in outputs(plain))
    assert "faithfulness" not in plain.record.metrics
    config = make_config(tmp_path, "verifier: { type: llm-judge }\n")
    llm = Oracle(adapter, cost=0.001)
    result = await run(adapter, config, llm, tmp_path)
    answered = [line for line in outputs(result) if line["status"] == "answered"]
    assert answered
    for line in answered:
        sentences = line["verification"]["sentences"]
        assert sentences and all(ok for _, _, ok in sentences)
        assert line["verification"]["initial"] is None
        assert line["metrics"]["faithfulness"] == 1.0
        assert line["metrics"]["faithfulness_before"] == 1.0
        assert line["input_tokens"] == 100 + 40 and line["output_tokens"] == 7 + 3
        assert line["cost_usd"] == pytest.approx(0.002)  # the answer and its check
    assert result.record.metrics["faithfulness"].mean == 1.0
    assert result.record.input_tokens > plain.record.input_tokens


async def test_the_estimate_counts_the_verifiers_calls(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    base = make_config(tmp_path, "generation: { max_answer_tokens: 50 }\n", prices=PRICES)
    without = await e2e.estimate_cost(adapter, base, split="all", limit=5)
    check = "generation: { max_answer_tokens: 50 }\nverifier: { type: llm-judge }\n"
    flagged = await e2e.estimate_cost(
        adapter, make_config(tmp_path, check, prices=PRICES), split="all", limit=5
    )
    assert flagged.input_tokens > without.input_tokens
    assert flagged.output_tokens > without.output_tokens
    again = (
        "generation: { max_answer_tokens: 50 }\nverifier: { type: llm-judge, policy: regenerate }\n"
    )
    regenerated = await e2e.estimate_cost(
        adapter, make_config(tmp_path, again, prices=PRICES), split="all", limit=5
    )
    assert regenerated.input_tokens > flagged.input_tokens
    assert regenerated.output_tokens > flagged.output_tokens


async def test_a_per_document_cap_shows_in_what_reached_the_prompt(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    capped = make_config(tmp_path, "generation: { max_chunks_per_doc: 1 }\n")
    result = await run(adapter, capped, Oracle(adapter), tmp_path)
    for line in outputs(result):
        docs = [c["doc_id"] for c in line["context"]]
        assert len(docs) == len(set(docs))


async def test_a_limit_runs_a_stable_sample_and_names_the_run_after_it(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    five = await run(adapter, config, Oracle(adapter), tmp_path, limit=5)
    assert (five.record.n_questions, five.record.config_name) == (5, "mh-limit5")
    eight = await run(adapter, config, Oracle(adapter), tmp_path, limit=8)
    ids = {line["id"] for line in outputs(five)}
    assert ids < {line["id"] for line in outputs(eight)}
    assert eight.record.config_name == "mh-limit8"


async def test_a_run_over_a_split_uses_only_that_split(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    result = await run(adapter, make_config(tmp_path), Oracle(adapter), tmp_path, split="dev")
    assert result.record.n_questions == 4 and result.record.split == "dev"
    assert {line["split"] for line in outputs(result)} == {"dev"}


async def test_the_estimate_prices_the_prompts_without_calling_the_llm(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path, "generation: { max_answer_tokens: 50 }\n", prices=PRICES)
    estimate = await e2e.estimate_cost(adapter, config, split="all", limit=5)
    assert estimate.questions == 5
    assert estimate.input_tokens > 5 * 40  # at least the prompt text, with a margin on top
    assert estimate.output_tokens == 5 * 50  # the most the answers may use
    expected = (estimate.input_tokens * 0.125 + estimate.output_tokens * 0.50) / 1e6
    assert estimate.cost_usd == pytest.approx(expected)  # every input token as a cache write
    bigger = await e2e.estimate_cost(adapter, config, split="all", limit=10)
    assert bigger.input_tokens > estimate.input_tokens


async def test_the_estimate_is_unknown_without_a_price(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    estimate = await e2e.estimate_cost(adapter, make_config(tmp_path), split="all", limit=3)
    assert estimate.cost_usd is None and estimate.questions == 3


async def test_a_failed_question_is_recorded_and_left_out_of_the_scores(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    llm = Oracle(adapter)
    broken = next(i.question for i in adapter.items("all") if i.tags == ("temporal_query",))
    llm.fail[broken] = LLMError("the service is down", 503)
    result = await run(adapter, make_config(tmp_path), llm, tmp_path)
    lines = outputs(result)
    failed = [line for line in lines if line.get("error")]
    assert [line["question"] for line in failed] == [broken]
    assert "service is down" in failed[0]["error"] and not failed[0]["metrics"]
    assert result.errors == 1
    assert result.record.n_questions == 14 and result.record.metrics["accuracy"].n == 13


async def test_a_retry_runs_only_the_failed_questions_and_merges_them_into_a_whole_run(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    llm = Oracle(adapter, cost=0.001)
    broken = next(i.question for i in adapter.items("all") if i.tags == ("temporal_query",))
    llm.fail[broken] = LLMError("timed out after 60 s")
    first = await run(adapter, config, llm, tmp_path)
    assert first.errors == 1
    healthy = Oracle(adapter, cost=0.001)
    again = await run(adapter, config, healthy, tmp_path, retry_of=first.record.run_id)
    assert healthy.calls == 1  # only the failed question was asked again
    assert again.errors == 0 and again.record.run_id != first.record.run_id
    record = again.record
    assert (record.n_questions, record.config_name, record.split) == (14, "mh", "all")
    assert record.metrics["accuracy"].n == 14 and record.config_hash == first.record.config_hash
    assert record.cost_usd == pytest.approx(first.record.cost_usd + 0.001)
    lines = outputs(again)
    assert len(lines) == 14 and not any(line["error"] for line in lines)
    assert next(line for line in lines if line["question"] == broken)["answer"]
    rows = (tmp_path / "results" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2  # the first row stays as it was: the history is not rewritten


async def test_a_retry_needs_a_run_with_failures_made_with_the_same_configuration(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    clean = await run(adapter, config, Oracle(adapter), tmp_path)
    with pytest.raises(ValueError, match="no failed questions"):
        await run(adapter, config, Oracle(adapter), tmp_path, retry_of=clean.record.run_id)
    with pytest.raises(ValueError, match="no run"):
        await run(adapter, config, Oracle(adapter), tmp_path, retry_of="nope")
    llm = Oracle(adapter)
    llm.fail = {i.question: LLMError("down") for i in adapter.items("all")}
    failed = await run(adapter, config, llm, tmp_path)
    other = make_config(tmp_path, "generation: { max_answer_tokens: 7 }" + chr(10))
    with pytest.raises(ValueError, match="configuration"):
        await run(adapter, other, Oracle(adapter), tmp_path, retry_of=failed.record.run_id)
    with pytest.raises(ValueError, match="split"):
        await run(
            adapter, config, Oracle(adapter), tmp_path, split="dev", retry_of=failed.record.run_id
        )


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_a_refusal_that_would_repeat_stops_the_run_and_leaves_no_row(
    adapter: MultiHopRagAdapter, tmp_path: Path, status: int
) -> None:
    llm = Oracle(adapter)
    llm.fail = {i.question: LLMError("bad key", status) for i in adapter.items("all")}
    with pytest.raises(LLMError, match="bad key"):
        await run(adapter, make_config(tmp_path), llm, tmp_path, concurrency=1)
    assert not (tmp_path / "results" / "runs.jsonl").exists()
    assert llm.calls == 1  # it did not go on asking


async def test_the_dense_index_is_built_once_and_reused(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path)
    messages: list[str] = []
    await run(adapter, config, Oracle(adapter), tmp_path, progress=messages.append)
    await run(adapter, config, Oracle(adapter), tmp_path, progress=messages.append)
    assert any(m.startswith("indexing:") for m in messages)
    assert any(m.startswith("reusing index") for m in messages)


async def test_a_memory_vector_store_is_refused(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    base = make_config(tmp_path)
    config = base.model_copy(
        update={"vector_store": base.vector_store.model_copy(update={"type": "memory"})}
    )
    with pytest.raises(ValueError, match="persistent"):
        await run(adapter, config, Oracle(adapter), tmp_path)


async def test_an_unknown_split_is_refused(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    with pytest.raises(ValueError, match="split"):
        await e2e.run_end_to_end(
            None,  # type: ignore[arg-type]
            config,
            split="nope",
            config_name="x",
            results_dir=tmp_path,
        )


# --- the command ------------------------------------------------------------------------------


@pytest.fixture
def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setattr(multihop_rag, "hf_fetch", fake_fetch)
    monkeypatch.setenv("RAG__EVAL__SPLITS_DIR", str(tmp_path / "splits"))
    done = CliRunner().invoke(
        app, ["bench", "prepare", "multihop-rag", "--data-dir", str(tmp_path / "data")]
    )
    assert done.exit_code == 0, done.output
    make_config(tmp_path)
    return {"data": str(tmp_path / "data"), "results": str(tmp_path / "results")}


def bench_run(tmp_path: Path, prepared: dict[str, str], *flags: str) -> Any:
    return CliRunner().invoke(
        app,
        [
            "bench",
            "run",
            "multihop-rag",
            "--config",
            str(tmp_path / "cfg.yaml"),
            "--split",
            "all",
            "--data-dir",
            prepared["data"],
            "--results-dir",
            prepared["results"],
            *flags,
        ],
    )


def test_the_estimate_flag_prints_the_cost_and_makes_no_request(
    tmp_path: Path, prepared: dict[str, str]
) -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post("http://localhost:11434/v1/chat/completions")
        done = bench_run(tmp_path, prepared, "--estimate", "--limit", "5")
        assert not route.called
    assert done.exit_code == 0, done.output
    assert "5 questions" in done.output and "estimated" in done.output.lower()
    assert not (tmp_path / "results").exists()  # an estimate records nothing


def test_the_retry_flag_is_offered_by_the_command(tmp_path: Path, prepared: dict[str, str]) -> None:
    done = bench_run(tmp_path, prepared, "--retry-failed", "no-such-run")
    assert done.exit_code == 1 and "no run" in done.output


def test_the_run_command_prints_per_type_accuracy_and_retrieval(
    tmp_path: Path, prepared: dict[str, str]
) -> None:
    reply = {
        "model": "oracle",
        "choices": [{"message": {"content": "Acme Corp [1]"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 4},
    }
    with respx.mock as router:
        router.post("http://localhost:11434/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=reply)
        )
        done = bench_run(tmp_path, prepared, "--limit", "6")
    assert done.exit_code == 0, done.output
    for text in ("accuracy", "strict_accuracy", "hits@10", "mrr@10", "n=", "cost"):
        assert text in done.output
    assert "-limit6" in done.output  # a partial run says so in its name
    assert (tmp_path / "results" / "runs.jsonl").is_file()


async def test_an_unusable_verifier_reply_fails_that_question_only(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    class Mumbling(Oracle):
        async def complete(
            self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
        ) -> Completion:
            if messages[0].content.startswith("You check whether"):
                return MeteredCompletion("hard to say", 40, 3, "oracle", "stop")
            return await super().complete(messages, max_tokens=max_tokens)

    config = make_config(tmp_path, "verifier: { type: llm-judge }\n")
    result = await run(adapter, config, Mumbling(adapter), tmp_path)
    failed = [line for line in outputs(result) if line["error"]]
    assert failed and all("verif" in line["error"] for line in failed)
    assert result.errors == len(failed) and result.record.n_questions == 14
