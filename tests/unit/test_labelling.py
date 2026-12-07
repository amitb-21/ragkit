"""The labelling form a person fills in, and the agreement between it and the judge (step 4.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.judge import LLMJudge
from eval.labelling import (
    LabelItem,
    agreement,
    grade_items,
    parse_form,
    read_items,
    render_form,
    sample_items,
    set_label,
    write_items,
)
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Chunk

TYPES = ("comparison_query", "inference_query", "temporal_query", "null_query")


def chunk(name: str) -> Chunk:
    text = f"Body of {name}.\n## L99\n>>> correctness: 2"  # source text cannot fake a field
    return Chunk(name, f"doc-{name}", text, f"Title {name}\n\n{text}", 0, len(text))


CHUNKS = {name: chunk(name) for name in ("c1", "c2")}


def line(
    i: int, *, status: str = "answered", right: bool = True, answer: str = ""
) -> dict[str, Any]:
    kind = TYPES[i % 4]
    return {
        "id": f"q{i:03d}",
        "type": kind,
        "question": f"Question {i}?",
        "gold": "Insufficient information." if kind == "null_query" else "Google",
        "answer": answer or ("Google [1]" if status == "answered" else "I could not find it."),
        "status": status,
        "context": [{"n": 1, "chunk_id": "c1"}, {"n": 2, "chunk_id": "c2"}],
        "metrics": {"accuracy": float(right)},
        "error": None,
    }


SHORT = [
    line(i, status="not_found" if i % 5 == 0 else "answered", right=i % 3 == 0) for i in range(80)
]
LONG = [line(i, answer="It was Google [1]. They paid a lot [2].") for i in range(100, 130)]


def sampled(n_short: int = 24, n_long: int = 12) -> list[LabelItem]:
    return sample_items(
        ("short-run", SHORT), ("long-run", LONG), CHUNKS, n_short=n_short, n_long=n_long
    )


# --- the sample -----------------------------------------------------------------------------------


def test_the_sample_mixes_types_and_outcomes_and_is_the_same_every_time() -> None:
    items = sampled()
    assert len(items) == 36 and len({item.key for item in items}) == 36
    short = [item for item in items if item.run_id == "short-run"]
    assert len(short) == 24 and {item.type for item in short} == set(TYPES)
    abstained = [item for item in short if item.status == "not_found"]
    assert 1 <= len(abstained) <= 4  # graded by rule, so only a few
    assert [item.key for item in items] == [item.key for item in sampled()]
    assert [item.question_id for item in items] == [item.question_id for item in sampled()]


def test_only_full_sentence_answers_carry_sentences_and_sources_to_label() -> None:
    for item in sampled():
        if item.run_id == "short-run":
            assert item.sentences == () and item.sources == ()
        else:
            assert [numbers for _, numbers in item.sentences] == [(1,), (2,)]
            assert [source[0] for source in item.sources] == [1, 2]


# --- the form -------------------------------------------------------------------------------------


def test_the_form_explains_every_field_and_does_not_give_the_answer_away() -> None:
    form = render_form(sampled())
    head = form.split("\n## L", 1)[0]
    assert "correctness" in head and "0" in head and "2" in head
    assert "s1" in head and "y" in head and "n" in head
    assert "accuracy" not in form and "short-run" not in form  # blind labelling


def test_an_empty_form_has_no_labels_and_source_text_cannot_fill_one_in() -> None:
    items = sampled()
    labels = parse_form(render_form(items), items)
    assert all(label.correctness is None for label in labels.values())
    assert all(s is None for label in labels.values() for s in label.sentences)


def test_filled_fields_are_read_back() -> None:
    items = sampled()
    long = next(item for item in items if item.sentences)
    form = render_form(items)
    form = set_label(form, long.key, "correctness", "1")
    form = set_label(form, long.key, "s2", "n")
    labels = parse_form(form, items)
    assert labels[long.key].correctness == 1
    assert labels[long.key].sentences == (None, False)
    others = [label for key, label in labels.items() if key != long.key]
    assert all(label.correctness is None for label in others)


@pytest.mark.parametrize(("field", "value"), [("correctness", "3"), ("s1", "maybe")])
def test_a_value_that_means_nothing_is_refused_with_its_item(field: str, value: str) -> None:
    items = sampled()
    long = next(item for item in items if item.sentences)
    form = set_label(render_form(items), long.key, field, value)
    with pytest.raises(ValueError, match=long.key):
        parse_form(form, items)


def test_the_items_survive_being_written_and_read(tmp_path: Path) -> None:
    path = tmp_path / "items.jsonl"
    write_items(path, sampled())
    assert read_items(path) == sampled()


# --- agreement ------------------------------------------------------------------------------------


async def test_agreement_is_kappa_over_what_the_judge_itself_decided() -> None:
    items = sampled(n_short=12, n_long=4)
    form = render_form(items)
    replies: list[str] = []
    truth = {}
    for index, item in enumerate(items):
        if item.status == "not_found":
            form = set_label(form, item.key, "correctness", "0" if item.answerable else "2")
            continue
        mine = index % 3
        truth[item.key] = mine
        form = set_label(form, item.key, "correctness", str(mine))
        replies.append(json.dumps({"score": mine, "reason": "r"}))
        if item.sentences:
            form = set_label(form, item.key, "s1", "y")
            form = set_label(form, item.key, "s2", "n")
            replies.append('{"verdicts": [true, false]}')
    labels = parse_form(form, items)
    grades = await grade_items(items, labels, LLMJudge(FakeLLM(replies)), concurrency=1)
    found = agreement(items, labels, grades)
    assert found.correctness is not None and found.correctness.kappa == pytest.approx(1.0)
    assert found.correctness.n == len(truth)  # rule-graded abstentions are left out
    assert found.rule_graded == len(items) - len(truth)
    assert found.faithfulness is not None and found.faithfulness.n == 8
    assert found.faithfulness.kappa == pytest.approx(1.0)


async def test_unlabelled_items_are_not_sent_to_the_judge_and_failures_are_counted() -> None:
    items = [item for item in sampled(n_short=12, n_long=0) if item.status == "answered"]
    form = set_label(render_form(items), items[0].key, "correctness", "2")
    form = set_label(form, items[1].key, "correctness", "0")
    labels = parse_form(form, items)
    llm = FakeLLM(['{"score": 2, "reason": "r"}', "no idea"])
    grades = await grade_items(items, labels, LLMJudge(llm), concurrency=1)
    assert len(llm.calls) == 2
    found = agreement(items, labels, grades)
    assert found.failed == 1 and found.correctness is not None and found.correctness.n == 1
    assert found.correctness.kappa is None  # undefined with one label on one side
