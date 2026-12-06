"""An end-to-end run of a multi-turn benchmark: a collection per domain, the earlier turns as
history, rewriting on or off, and per-group scores (design 11.7, 13.5)."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from eval import e2e
from eval.benchmarks import mtrag
from eval.benchmarks.mtrag import DOMAINS, MtragAdapter, prepare
from ragkit.config import AppConfig, load_config
from ragkit.generate.llm.base import MeteredCompletion
from ragkit.models import Completion, Message

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "mtrag"
PATHS = {
    "mtrag-human/generation_tasks/reference.jsonl": "reference.jsonl",
    **{f"mtrag-human/retrieval_tasks/{d}/qrels/dev.tsv": f"qrels/{d}.tsv" for d in DOMAINS},
}


def fake_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    target = directory / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if filename in PATHS:
        shutil.copy(FIXTURES / PATHS[filename], target)
    else:
        domain = Path(filename).name.removesuffix(".jsonl.zip")
        with zipfile.ZipFile(target, "w") as archive:
            archive.write(FIXTURES / "corpora" / f"{domain}.jsonl", f"{domain}.jsonl")
    return target


class Talker:
    """Rewrites a follow-up by adding the earlier question; answers with the first source's text,
    or NOT_FOUND to a question about chess. Records every prompt."""

    model_id = "talker"

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.rewrites = 0

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion:
        prompt = "\n".join(m.content for m in messages)
        self.prompts.append(prompt)
        if "standalone question" in messages[0].content:
            self.rewrites += 1
            earlier = re.findall(r"^User: (.*)$", prompt, flags=re.MULTILINE)[-1]
            return MeteredCompletion(
                f"{earlier} Tell me more.", 50, 6, "talker", "stop", cost_usd=0.0001
            )
        if "chess" in prompt.rsplit("Question:", 1)[1]:
            return MeteredCompletion("NOT_FOUND", 80, 2, "talker", "stop", cost_usd=0.0002)
        source = re.search(r"^\[1\][^\n]*?\) (.*)$", prompt, flags=re.MULTILINE)
        text = source.group(1) if source else "nothing"
        return MeteredCompletion(f"{text} [1]", 80, 9, "talker", "stop", cost_usd=0.0002)

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def make_config(tmp_path: Path, rewriting: bool = True) -> AppConfig:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { type: fixed, tokenizer: words, max_tokens: 60, min_tokens: 5,"
        " overlap_tokens: 5 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        "retrieval: { sources: [dense] }\n"
        "llm: { base_url: 'http://localhost:11434/v1', model: talker, use_api_key: false,"
        " prices: { talker: { input_usd_per_mtok: 0.10, cached_input_usd_per_mtok: 0.01,"
        " cache_write_usd_per_mtok: 0.125, output_usd_per_mtok: 0.50 } } }\n"
        f"conversation: {{ enabled: {str(rewriting).lower()}, condense_when: always,"
        f" path: '{(tmp_path / 'sessions.sqlite').as_posix()}' }}\n",
        encoding="utf-8",
    )
    return load_config(path)


@pytest.fixture
def adapter(tmp_path: Path) -> MtragAdapter:
    prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    return mtrag.adapter_for(tmp_path / "data", tmp_path / "splits")


async def run(
    adapter: MtragAdapter, config: AppConfig, llm: Talker, tmp_path: Path, **options: Any
) -> e2e.E2EResult:
    settings: dict[str, Any] = {
        "split": "all",
        "config_name": "mt",
        "results_dir": tmp_path / "results",
        "git_commit": "abc123",
        "llm": llm,
    }
    return await e2e.run_end_to_end(adapter, config, **{**settings, **options})


def outputs(result: e2e.E2EResult) -> dict[str, dict[str, Any]]:
    lines = result.outputs_path.read_text(encoding="utf-8").splitlines()
    return {line["id"]: line for line in map(json.loads, lines)}


async def test_each_task_is_retrieved_from_its_own_domains_corpus(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    result = await run(adapter, make_config(tmp_path), Talker(), tmp_path)
    lines = outputs(result)
    assert len(lines) == 20
    for task_id, line in lines.items():
        domain = task_id.removesuffix("conv0<::>1").split("conv")[0]
        assert domain in DOMAINS
        assert all(r["doc_id"].startswith(f"{domain}-") for r in line["retrieved"]), task_id
    assert result.record.n_questions == 20 and result.record.benchmark == "mtrag"


async def test_a_later_turn_sees_the_earlier_turns_and_a_first_turn_does_not(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    llm = Talker()
    await run(adapter, make_config(tmp_path, rewriting=False), llm, tmp_path)
    answers = [p for p in llm.prompts if "Question:" in p]
    with_history = [p for p in answers if "Earlier in this conversation" in p]
    assert len(answers) == 20 - 0 and len(with_history) == 12  # the 12 later turns
    assert all("not a source" in p for p in with_history)
    assert llm.rewrites == 0


async def test_with_rewriting_a_later_turn_is_retrieved_with_its_standalone_question(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    llm = Talker()
    result = await run(adapter, make_config(tmp_path, rewriting=True), llm, tmp_path)
    lines = outputs(result)
    later = lines["clapnqconv0<::>2"]
    assert later["standalone"] == "What is the zephyr bridge opening year? Tell me more."
    assert later["retrieved"][0]["doc_id"].startswith("clapnq-")
    assert lines["clapnqconv0<::>1"]["standalone"] == ""  # a first turn is not rewritten
    assert llm.rewrites == 12


async def test_rewriting_costs_are_in_the_totals_and_off_means_none(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    on_llm, off_llm = Talker(), Talker()
    on = await run(adapter, make_config(tmp_path, True), on_llm, tmp_path)
    off = await run(adapter, make_config(tmp_path, False), off_llm, tmp_path)
    assert on.record.input_tokens > off.record.input_tokens
    assert on.record.cost_usd > off.record.cost_usd
    rewrite_in = 12 * 50
    assert on.record.input_tokens - off.record.input_tokens >= rewrite_in
    assert on.record.config_hash != off.record.config_hash  # on and off are different configs


async def test_scores_are_summarised_by_every_tag_of_the_task(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    metrics = (await run(adapter, make_config(tmp_path), Talker(), tmp_path)).record.metrics
    assert metrics["recall@5"].n == 16 and metrics["ndcg@5"].n == 16  # tasks with a gold passage
    assert metrics["recall@5/first_turn"].n == 8 and metrics["recall@5/later_turn"].n == 8
    assert metrics["recall@5/clapnq"].n == 4 and metrics["recall@5/partial"].n == 4
    assert metrics["null_abstained"].n == 4 and metrics["null_abstained"].mean == 1.0
    assert metrics["null_abstained/unanswerable"].n == 4
    assert metrics["recall"].n == 16 and "recall/later_turn" in metrics
    assert "rouge_l/answerable" in metrics and "false_abstention/govt" in metrics


async def test_a_benchmark_run_does_not_store_sessions(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    await run(adapter, make_config(tmp_path), Talker(), tmp_path)
    assert not (tmp_path / "sessions.sqlite").exists()


async def test_the_estimate_counts_the_history_and_the_rewrites(
    adapter: MtragAdapter, tmp_path: Path
) -> None:
    on = await e2e.estimate_cost(adapter, make_config(tmp_path, True), split="all")
    off = await e2e.estimate_cost(adapter, make_config(tmp_path, False), split="all")
    assert on.questions == off.questions == 20
    assert on.input_tokens > off.input_tokens and on.output_tokens > off.output_tokens
    assert on.cost_usd is not None and off.cost_usd is not None and on.cost_usd > off.cost_usd


def test_the_run_command_estimates_a_multi_turn_benchmark_without_calling_the_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    import respx
    from typer.testing import CliRunner

    from ragkit.cli import app

    monkeypatch.setattr(mtrag, "github_fetch", fake_fetch)
    monkeypatch.setenv("RAG__EVAL__SPLITS_DIR", str(tmp_path / "splits"))
    data = str(tmp_path / "data")
    assert CliRunner().invoke(app, ["bench", "prepare", "mtrag", "--data-dir", data]).exit_code == 0
    make_config(tmp_path)
    with respx.mock(assert_all_called=False) as router:
        route = router.post("http://localhost:11434/v1/chat/completions").mock(
            return_value=httpx.Response(500)
        )
        done = CliRunner().invoke(
            app,
            [
                *("bench", "run", "mtrag", "--config", str(tmp_path / "cfg.yaml")),
                *("--split", "all", "--data-dir", data, "--estimate"),
                *("--results-dir", str(tmp_path / "results")),
            ],
        )
        assert not route.called
    assert done.exit_code == 0, done.output
    assert "20 questions" in done.output and "estimated" in done.output.lower()
    assert not (tmp_path / "results").exists()
