"""Grading a finished run, estimating what it would cost, and the commands around the labelling
form (step 4.4). The judge is a scripted model throughout."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from eval import judging
from eval.benchmarks import multihop_rag
from eval.benchmarks.multihop_rag import MultiHopRagAdapter, prepare
from eval.judge import LLMJudge
from eval.labelling import read_items, set_label
from eval.schema import RunRecord
from ragkit.cli import app
from ragkit.generate.llm.base import MeteredCompletion
from ragkit.models import Completion, Message
from tests.unit.test_e2e import Oracle, fake_fetch, make_config, run


@pytest.fixture
def adapter(tmp_path: Path) -> MultiHopRagAdapter:
    prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    return multihop_rag.adapter_for(tmp_path / "data", tmp_path / "splits")


class Referee:
    model_id = "referee"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion:
        self.calls += 1
        asked = re.search(r"exactly (\d+) verdict", messages[1].content)
        if asked:
            reply = json.dumps({"verdicts": [True] * int(asked[1])})
        else:
            reply = '{"score": 2, "reason": "same"}'
        return MeteredCompletion(reply, 50, 5, "referee", "stop", cost_usd=0.001)

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


async def test_a_finished_run_is_graded_and_gets_a_results_row(
    adapter: MultiHopRagAdapter,
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    done = await run(adapter, config, Oracle(adapter), tmp_path)
    referee = Referee()
    graded = await judging.grade_run(
        adapter,
        config,
        done.record.run_id,
        LLMJudge(referee),
        results_dir=tmp_path / "results",
        git_commit="def456",
    )
    record = graded.record
    assert record.config_name == "judge-mh" and record.git_commit == "def456"
    assert record.model_ids == {"llm": "oracle", "judge": "referee"}
    assert record.split == "all" and record.n_questions == 14 and graded.failed == 0
    assert record.metrics["judge_faithfulness"].mean == 1.0
    assert 0 < record.metrics["judge_correctness"].mean <= 2
    assert record.input_tokens == referee.calls * 50
    assert record.cost_usd == pytest.approx(referee.calls * 0.001)
    rows = (tmp_path / "results" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert RunRecord.model_validate_json(rows[-1]) == record
    lines = (tmp_path / "results" / done.record.run_id / "judgments.jsonl").read_text("utf-8")
    assert len(lines.splitlines()) == 14


async def test_an_estimate_counts_the_prompts_and_calls_nothing(
    adapter: MultiHopRagAdapter,
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    done = await run(adapter, config, Oracle(adapter), tmp_path)
    before = (tmp_path / "results" / "runs.jsonl").read_text("utf-8")
    estimate = await judging.estimate_run(
        adapter, config, done.record.run_id, results_dir=tmp_path / "results"
    )
    assert estimate.calls > 0 and estimate.input_tokens > 0 and estimate.output_tokens > 0
    assert (tmp_path / "results" / "runs.jsonl").read_text("utf-8") == before


async def test_a_run_made_with_another_chunking_is_refused(
    adapter: MultiHopRagAdapter,
    tmp_path: Path,
) -> None:
    done = await run(adapter, make_config(tmp_path), Oracle(adapter), tmp_path)
    other = make_config(tmp_path, "collection: elsewhere\n")
    text = (tmp_path / "cfg.yaml").read_text("utf-8").replace("max_tokens: 40", "max_tokens: 30")
    (tmp_path / "cfg.yaml").write_text(text, encoding="utf-8")
    from ragkit.config import load_config

    other = load_config(tmp_path / "cfg.yaml")
    with pytest.raises(ValueError, match="same chunking"):
        await judging.grade_run(
            adapter,
            other,
            done.record.run_id,
            LLMJudge(Referee()),
            results_dir=tmp_path / "results",
        )


# --- the commands ---------------------------------------------------------------------------------


@pytest.fixture
def form(adapter: MultiHopRagAdapter, tmp_path: Path) -> Path:
    """A labelling form sampled from two runs of the fixture benchmark."""
    import asyncio

    config = make_config(tmp_path)
    short = asyncio.run(run(adapter, config, Oracle(adapter), tmp_path, config_name="short"))
    long = asyncio.run(run(adapter, config, Oracle(adapter), tmp_path, config_name="long"))
    path = tmp_path / "labels" / "form.md"
    asyncio.run(
        judging.make_form(
            adapter,
            config,
            short.record.run_id,
            long.record.run_id,
            path,
            results_dir=tmp_path / "results",
            n_short=6,
            n_long=3,
        )
    )
    return path


def test_the_form_is_written_with_its_items_and_never_overwritten(
    form: Path,
    adapter: MultiHopRagAdapter,
    tmp_path: Path,
) -> None:
    import asyncio

    items = read_items(form.with_suffix(".items.jsonl"))
    assert len(items) == 9 and ">>> correctness:" in form.read_text("utf-8")
    form.write_text("my labels", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        asyncio.run(
            judging.make_form(
                adapter,
                make_config(tmp_path),
                items[0].run_id,
                items[0].run_id,
                form,
                results_dir=tmp_path / "results",
                n_short=2,
                n_long=1,
            )
        )
    assert form.read_text("utf-8") == "my labels"


def test_the_label_command_records_what_is_typed_and_can_be_stopped(form: Path) -> None:
    done = CliRunner().invoke(app, ["eval", "label", str(form)], input="2\n" + "q\n" * 3)
    assert done.exit_code == 0, done.output
    assert ">>> correctness: 2" in form.read_text("utf-8")


def test_judge_agreement_needs_labels(form: Path, tmp_path: Path) -> None:
    done = CliRunner().invoke(
        app, ["eval", "judge-agreement", str(form), "--config", str(tmp_path / "cfg.yaml")]
    )
    assert done.exit_code == 1 and "no labels" in done.output


async def test_agreement_saves_labels_without_dataset_text_and_a_results_row(
    form: Path, tmp_path: Path
) -> None:
    items = read_items(form.with_suffix(".items.jsonl"))
    text = form.read_text("utf-8")
    for index, item in enumerate(items):
        text = set_label(text, item.key, "correctness", str(index % 3))
    form.write_text(text, encoding="utf-8")
    out = tmp_path / "labels.json"
    found = await judging.measure_agreement(
        make_config(tmp_path),
        form,
        LLMJudge(Referee()),
        out=out,
        results_dir=tmp_path / "results",
        git_commit="abc",
    )
    assert found.agreement.correctness is not None
    saved = json.loads(out.read_text("utf-8"))
    assert saved["judge_model"] == "referee" and len(saved["items"]) == 9
    assert saved["prompts"] == ["judge_correctness_v1", "judge_faithfulness_v1"]
    flat = out.read_text("utf-8")
    assert all(item.question not in flat for item in items)
    assert all(s[2][:40] not in flat for item in items for s in item.sources)
    rows = (tmp_path / "results" / "runs.jsonl").read_text("utf-8").splitlines()
    assert RunRecord.model_validate_json(rows[-1]).config_name == "judge-agreement"


async def test_the_row_counts_what_failed_grades_cost(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    class Mumbling(Referee):
        async def complete(
            self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
        ) -> Completion:
            self.calls += 1
            return MeteredCompletion("hm", 50, 5, "referee", "stop", cost_usd=0.001)

    config = make_config(tmp_path)
    done = await run(adapter, config, Oracle(adapter), tmp_path)
    referee = Mumbling()
    graded = await judging.grade_run(
        adapter, config, done.record.run_id, LLMJudge(referee), results_dir=tmp_path / "results"
    )
    assert graded.failed == referee.calls > 0
    assert graded.record.cost_usd == pytest.approx(referee.calls * 0.001)
    assert graded.record.input_tokens == referee.calls * 50
