"""Calibrating the abstention threshold without calling an LLM (plan step 4.2).

A question abstains when its best reranker score is below the threshold (or nothing was retrieved).
The label is "unanswerable"; the sweep shows, for every threshold, how many unanswerable questions
it catches and how many answerable ones it gives up on.
"""

from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from eval import calibrate
from eval.benchmarks import multihop_rag
from eval.benchmarks.multihop_rag import MultiHopRagAdapter, prepare
from eval.calibrate import ScoredQuestion
from ragkit.cli import app
from ragkit.config import AppConfig, load_config
from ragkit.models import Completion, Message

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "multihop"


def q(qid: str, unanswerable: bool, score: float | None) -> ScoredQuestion:
    return ScoredQuestion(qid, unanswerable, score)


# Unanswerable: u1 0.1, u2 0.2, u3 0.6. Answerable: a1 0.3, a2 0.7, a3 0.8, a4 0.9, a5 none found.
QUESTIONS = [
    q("u1", True, 0.1),
    q("u2", True, 0.2),
    q("u3", True, 0.6),
    q("a1", False, 0.3),
    q("a2", False, 0.7),
    q("a3", False, 0.8),
    q("a4", False, 0.9),
    q("a5", False, None),
]


def at(points: list[calibrate.Point], threshold: float) -> calibrate.Point:
    return next(p for p in points if p.threshold == pytest.approx(threshold))


def test_the_sweep_has_a_point_between_every_two_scores_and_one_at_each_end() -> None:
    points = calibrate.sweep(QUESTIONS)
    thresholds = [p.threshold for p in points]
    assert thresholds[0] == -math.inf and thresholds[-1] == math.inf
    assert thresholds[1:-1] == pytest.approx([0.15, 0.25, 0.45, 0.65, 0.75, 0.85])
    assert thresholds == sorted(thresholds)


def test_a_threshold_abstains_below_it_and_a_question_with_no_score_always_does() -> None:
    points = calibrate.sweep(QUESTIONS)
    nothing = points[0]  # -inf: only the question with nothing retrieved abstains
    assert nothing.abstained == 1
    assert nothing.abstain_recall == 0.0 and nothing.false_abstention == pytest.approx(1 / 5)
    assert nothing.abstain_precision == 0.0  # the one it abstained on was answerable
    middle = at(points, 0.45)  # u1, u2, a1 and a5 abstain
    assert middle.abstained == 4
    assert middle.abstain_recall == pytest.approx(2 / 3)
    assert middle.abstain_precision == pytest.approx(2 / 4)
    assert middle.false_abstention == pytest.approx(2 / 5)  # a1 and a5
    everything = points[-1]
    assert everything.abstain_recall == 1.0 and everything.false_abstention == 1.0
    assert everything.abstain_precision == pytest.approx(3 / 8)


def test_recall_never_falls_and_false_abstention_never_falls_as_the_threshold_rises() -> None:
    points = calibrate.sweep(QUESTIONS)
    recalls = [p.abstain_recall for p in points]
    falses = [p.false_abstention for p in points]
    assert recalls == sorted(recalls) and falses == sorted(falses)


def test_precision_is_undefined_when_nothing_abstains() -> None:
    questions = [q("u1", True, 0.5), q("a1", False, 0.6)]
    assert calibrate.sweep(questions)[0].abstain_precision is None


def test_a_sweep_needs_both_kinds_of_question() -> None:
    with pytest.raises(ValueError, match="unanswerable"):
        calibrate.sweep([q("a1", False, 0.5)])
    with pytest.raises(ValueError, match="answerable"):
        calibrate.sweep([q("u1", True, 0.5)])


def test_the_operating_point_catches_most_unanswerable_within_the_false_abstention_budget() -> None:
    points = calibrate.sweep(QUESTIONS)
    # a5 (nothing retrieved) always abstains, so no threshold gives up fewer than 1 in 5 answerable
    chosen = calibrate.choose(points, max_false_abstention=0.4)
    # 0.65 catches all three unanswerable questions and gives up a1 and a5: 2 in 5
    assert chosen.threshold == pytest.approx(0.65)
    assert (chosen.abstain_recall, chosen.false_abstention) == (1.0, pytest.approx(0.4))
    # within 1 in 5 only u1 and u2 can be caught (0.25), u3 needs a1 given up too
    tight = calibrate.choose(points, max_false_abstention=0.2)
    assert tight.threshold == pytest.approx(0.25) and tight.abstain_recall == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="no threshold"):
        calibrate.choose(points, max_false_abstention=0.1)


def test_among_equal_recall_the_choice_is_the_one_that_gives_up_the_fewest_answerable() -> None:
    questions = [q("u1", True, 0.1), q("a1", False, 0.5), q("a2", False, 0.9)]
    chosen = calibrate.choose(calibrate.sweep(questions), max_false_abstention=1.0)
    assert chosen.abstain_recall == 1.0
    assert chosen.threshold == pytest.approx(0.3)  # not 0.7 or inf, which give up a1 as well


def lines(**accuracy: float) -> list[dict[str, Any]]:
    return [{"id": qid, "metrics": {"accuracy": value}} for qid, value in accuracy.items()]


def test_gated_accuracy_replays_a_run_with_the_gate_in_front_of_it() -> None:
    # The run: the model answered a2 and a4 right and a1, a3 wrong, abstained on all unanswerable
    # ones (so right on them), and said nothing sensible for a5.
    run = lines(u1=1.0, u2=1.0, u3=1.0, a1=0.0, a2=1.0, a3=0.0, a4=1.0, a5=0.0)
    open_gate = calibrate.gated_accuracy(QUESTIONS, run, -math.inf)
    assert open_gate == pytest.approx(
        5 / 8
    )  # u1 u2 u3 a2 a4 right; a5 abstains for want of a score
    closed = calibrate.gated_accuracy(QUESTIONS, run, 0.75)
    # abstains: u1 u2 u3 (right), a1 a2 a5 (wrong); the rest as the run had them: a3 wrong, a4 right
    assert closed == pytest.approx((3 + 1) / 8)
    best = calibrate.gated_accuracy(QUESTIONS, run, 0.25)
    assert best == pytest.approx((3 + 1 + 1) / 8)  # a2 and a4 right, a3 wrong; a1 kept (0.3)


def test_gated_accuracy_ignores_questions_the_run_did_not_score() -> None:
    run = lines(u1=1.0, a2=1.0)
    assert calibrate.gated_accuracy(QUESTIONS, run, -math.inf) == 1.0
    with pytest.raises(ValueError, match="no question"):
        calibrate.gated_accuracy(QUESTIONS, [], 0.5)


def test_a_given_threshold_is_evaluated_like_a_swept_one() -> None:
    points = calibrate.sweep(QUESTIONS)
    here, swept = calibrate.at_threshold(QUESTIONS, 0.45), at(points, 0.45)
    assert (here.abstained, here.abstain_recall, here.false_abstention) == (
        swept.abstained,
        swept.abstain_recall,
        swept.false_abstention,
    )
    assert calibrate.at_threshold(QUESTIONS, 0.5).abstained == 4  # u1 u2 a1 a5
    with pytest.raises(ValueError, match="unanswerable"):
        calibrate.at_threshold([q("a1", False, 0.5)], 0.5)


def test_the_table_can_carry_the_accuracy_of_a_run_replayed_at_each_threshold() -> None:
    points = calibrate.sweep(QUESTIONS)
    chosen = calibrate.choose(points, max_false_abstention=0.4)
    plain = calibrate.format_table(points, chosen)
    assert "accuracy" not in plain
    run = lines(u1=1.0, u2=1.0, u3=1.0, a1=0.0, a2=1.0, a3=0.0, a4=1.0, a5=0.0)
    table = calibrate.format_table(
        points, chosen, accuracy=lambda t: calibrate.gated_accuracy(QUESTIONS, run, t)
    )
    assert "accuracy" in table.splitlines()[0]
    chosen_row = next(row for row in table.splitlines() if "chosen" in row)
    assert f"{calibrate.gated_accuracy(QUESTIONS, run, chosen.threshold):.3f}" in chosen_row


def test_scores_saved_to_a_file_come_back_the_same(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "scores.json"
    calibrate.save_scores(path, QUESTIONS)
    assert calibrate.load_scores(path) == QUESTIONS
    with pytest.raises(ValueError, match="scores"):
        calibrate.load_scores(tmp_path / "missing.json")


def test_the_plot_is_a_well_formed_svg_that_marks_the_chosen_threshold() -> None:
    points = calibrate.sweep(QUESTIONS)
    chosen = calibrate.choose(points, max_false_abstention=0.4)
    svg = calibrate.render_svg(points, chosen, title="multihop-rag dev")
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "multihop-rag dev" in svg and "precision" in svg and "false abstention" in svg
    assert "0.65" in svg  # the chosen threshold is written on it
    assert "inf" not in svg.replace("info", "")  # the open ends are clamped, not printed


# --- scoring questions with a real retrieval and a reranker, and no LLM ---------------------------


class NoLLM:
    model_id = "none"

    async def complete(self, messages: Sequence[Message], **kwargs: Any) -> Completion:
        raise AssertionError("calibration must not call the LLM")

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("calibration must not call the LLM")


def fake_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    target = directory / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / filename, target)
    return target


@pytest.fixture
def adapter(tmp_path: Path) -> MultiHopRagAdapter:
    prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    return multihop_rag.adapter_for(tmp_path / "data", tmp_path / "splits")


def make_config(tmp_path: Path, reranker: str = "reranker: { type: fake }\n") -> AppConfig:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { type: fixed, tokenizer: words, max_tokens: 40, min_tokens: 5,"
        " overlap_tokens: 5 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        "retrieval: { sources: [bm25] }\n"
        "llm: { base_url: 'http://localhost:11434/v1', model: m, use_api_key: false }\n" + reranker,
        encoding="utf-8",
    )
    return load_config(path)


async def test_every_question_gets_its_best_reranker_score_and_the_label(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    scored = await calibrate.score_questions(
        adapter, make_config(tmp_path), split="dev", llm=NoLLM()
    )
    items = {i.id: i for i in adapter.items("dev")}
    assert {s.id for s in scored} == set(items) and len(scored) == 4
    assert all(s.unanswerable == (not items[s.id].answerable) for s in scored)
    assert any(s.unanswerable for s in scored) and any(not s.unanswerable for s in scored)
    found = [s.score for s in scored if s.score is not None]
    assert found and all(score >= 0 for score in found)  # the fake reranker counts words


async def test_scoring_needs_a_reranker_because_other_scores_mean_nothing_here(
    adapter: MultiHopRagAdapter, tmp_path: Path
) -> None:
    config = make_config(tmp_path, "reranker: { type: none }\n")
    with pytest.raises(ValueError, match="reranker"):
        await calibrate.score_questions(adapter, config, split="dev", llm=NoLLM())


@pytest.mark.parametrize("split", ["test", "all"])
async def test_only_the_dev_split_may_choose_a_threshold(
    adapter: MultiHopRagAdapter, tmp_path: Path, split: str
) -> None:
    with pytest.raises(ValueError, match="dev split only"):
        await calibrate.score_questions(adapter, make_config(tmp_path), split=split, llm=NoLLM())


# --- the command ----------------------------------------------------------------------------------


def test_the_command_sweeps_chooses_and_writes_the_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(multihop_rag, "hf_fetch", fake_fetch)
    monkeypatch.setenv("RAG__EVAL__SPLITS_DIR", str(tmp_path / "splits"))
    data = str(tmp_path / "data")
    done = CliRunner().invoke(app, ["bench", "prepare", "multihop-rag", "--data-dir", data])
    assert done.exit_code == 0, done.output
    make_config(tmp_path)
    plot = tmp_path / "plot.svg"
    done = CliRunner().invoke(
        app,
        [
            "eval",
            "calibrate-abstention",
            "--benchmark",
            "multihop-rag",
            "--config",
            str(tmp_path / "cfg.yaml"),
            "--data-dir",
            data,
            "--max-false-abstention",
            "0.5",
            "--plot",
            str(plot),
        ],
    )
    assert done.exit_code == 0, done.output
    assert "chosen threshold" in done.output.lower() and "unanswerable" in done.output
    ET.fromstring(plot.read_text(encoding="utf-8"))
    assert not (tmp_path / "results").exists()  # nothing is recorded as a benchmark run
    rows = [json.loads(x) for x in done.output.splitlines() if x.startswith("{")]
    assert rows == []  # a table for people, not json
