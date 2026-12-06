"""MultiHop-RAG: the adapter, the stratified split, and the official scorers (design 15).

The reference functions at the top are the scoring code of the benchmark's repository,
https://github.com/yixuantt/MultiHop-RAG (``qa_evaluate.py`` and ``retrieval_evaluate.py``, read on
2026-12-06), reproduced here only so that our scorers can be compared with it on random input.
The repository states no licence for its code files; the dataset is ODC-By.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from eval.benchmarks import multihop_rag
from eval.benchmarks.base import freeze_split, load_split, sample_ids
from eval.benchmarks.multihop_rag import (
    ABSTAIN_ANSWER,
    MultiHopRagAdapter,
    extract_answer,
    official_correct,
    official_retrieval,
    prepare,
    strict_correct,
)
from ragkit.cli import app
from ragkit.models import Answer, Chunk, ScoredChunk

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "multihop"


# --- the official code, for comparison -------------------------------------------------------


def reference_has_intersection(prediction: str, gold: str) -> bool:
    return bool(set(prediction.split()).intersection(gold.split()))


def reference_extract_answer(text: str) -> str:
    match = re.search(r'The answer to the question is "(.*?)"', text)
    return match.group(1) if match else text


def reference_correct(model_answer: str, gold: str) -> bool:
    prediction = reference_extract_answer(model_answer)
    return reference_has_intersection(prediction.lower(), gold.lower())


def reference_retrieval(retrieved: list[str], gold: list[str]) -> dict[str, float]:
    hits_at_10_flag = False
    hits_at_4_flag = False
    average_precision_sum = 0.0
    first_relevant_rank = None
    find_gold: list[str] = []
    gold = [item.replace(" ", "").replace("\n", "") for item in gold]
    retrieved = [item.replace(" ", "").replace("\n", "") for item in retrieved]
    for rank, retrieved_item in enumerate(retrieved[:11], start=1):
        if any(gold_item in retrieved_item for gold_item in gold):  # noqa: SIM102 (as official)
            if rank <= 10:
                hits_at_10_flag = True
                if first_relevant_rank is None:
                    first_relevant_rank = rank
                if rank <= 4:
                    hits_at_4_flag = True
                count = 0
                for gold_item in gold:
                    if gold_item in retrieved_item and gold_item not in find_gold:
                        count = count + 1
                        find_gold.append(gold_item)
                average_precision_sum += count / rank
    return {
        "hits@10": float(hits_at_10_flag),
        "hits@4": float(hits_at_4_flag),
        "map@10": average_precision_sum / min(len(gold), 10),
        "mrr@10": 1 / first_relevant_rank if first_relevant_rank else 0.0,
    }


# --- the official answer scorer ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("prediction", "gold", "correct"),
    [
        ("Yes", "Yes", True),
        ("yes", "Yes", True),  # lowercased
        ("Yes.", "Yes", False),  # punctuation is not stripped
        ("Yes, they did", "Yes", False),  # "yes," is a different word
        ("Yes they did", "Yes", True),  # one shared word is enough
        ("Sam Altman", "Sam Bankman-Fried", True),  # the official rule is that lenient
        ("Donald Trump", "Sam Bankman-Fried", False),
        ("No", "Yes", False),
        ("Insufficient Information", "Insufficient information.", True),  # "insufficient"
        ("", "Yes", False),
    ],
)
def test_the_official_answer_rule_is_a_shared_word_after_lowercasing(
    prediction: str, gold: str, correct: bool
) -> None:
    assert official_correct(prediction, gold) is correct
    assert reference_correct(prediction, gold) is correct


def test_a_quoted_answer_is_extracted_as_the_official_scorer_does() -> None:
    text = 'Reasoning... The answer to the question is "Sam Bankman-Fried" as reported.'
    assert extract_answer(text) == "Sam Bankman-Fried" == reference_extract_answer(text)
    assert official_correct(text, "Sam Bankman-Fried") is reference_correct(
        text, "Sam Bankman-Fried"
    )
    assert extract_answer("no quotes here") == "no quotes here"


def test_the_answer_rule_agrees_with_the_official_code_on_random_text() -> None:
    rng = np.random.default_rng(3)
    words = [
        "Yes",
        "no",
        "Acme",
        "Corp.",
        "Sam",
        "Bankman-Fried",
        "the",
        "of",
        "[1]",
        "Insufficient",
    ]

    def phrase() -> str:
        return " ".join(rng.choice(words, size=int(rng.integers(0, 5))))

    for _ in range(500):
        prediction, gold = phrase(), phrase()
        assert official_correct(prediction, gold) is reference_correct(prediction, gold)


@pytest.mark.parametrize(
    ("prediction", "gold", "correct"),
    [
        ("Yes [1]", "Yes", True),
        ("yes.", "Yes", True),
        ("Sam Bankman-Fried [2][3]", "Sam Bankman-Fried", True),
        ("The answer is Acme Corp.", "Acme Corp", True),  # the whole gold phrase, as words
        ("Sam Altman", "Sam Bankman-Fried", False),
        ("Acmecorp", "Acme Corp", False),
        ("No", "Yes", False),
        ("Nobody knows", "No", False),  # whole words only
    ],
)
def test_the_strict_rule_needs_the_whole_gold_answer(
    prediction: str, gold: str, correct: bool
) -> None:
    assert strict_correct(prediction, gold) is correct


# --- the official retrieval scorer ------------------------------------------------------------

GOLD = ["Acme bought Harbor.", "Shares rose four percent."]


def test_retrieval_is_scored_by_a_gold_fact_inside_a_chunk_ignoring_spaces_and_newlines() -> None:
    chunks = ["unrelated text", "...Acme bought\nHarbor. And more", "Shares  rose four percent."]
    got = official_retrieval(chunks, GOLD)
    assert got == {
        "hits@10": 1.0,
        "hits@4": 1.0,
        "map@10": pytest.approx((1 / 2 + 1 / 3) / 2),
        "mrr@10": 0.5,
    }
    assert got == reference_retrieval(chunks, GOLD)


def test_only_the_first_ten_chunks_count_and_hits_at_four_the_first_four() -> None:
    chunks = ["x"] * 4 + ["Acme bought Harbor."] + ["x"] * 5 + ["Shares rose four percent."]
    got = official_retrieval(chunks, GOLD)
    assert (got["hits@10"], got["hits@4"], got["mrr@10"]) == (1.0, 0.0, 0.2)
    assert got["map@10"] == pytest.approx((1 / 5) / 2)  # the fact at rank 11 is ignored
    assert official_retrieval(["x"] * 10 + ["Acme bought Harbor."], GOLD)["hits@10"] == 0.0


def test_one_chunk_with_both_facts_counts_both_at_its_rank() -> None:
    got = official_retrieval(["Acme bought Harbor. Shares rose four percent."], GOLD)
    assert got["map@10"] == 1.0 and got["mrr@10"] == 1.0


def test_no_chunks_scores_zero() -> None:
    zero = {"hits@10": 0.0, "hits@4": 0.0, "map@10": 0.0, "mrr@10": 0.0}
    assert official_retrieval([], GOLD) == zero


def test_retrieval_agrees_with_the_official_code_on_random_runs() -> None:
    rng = np.random.default_rng(11)
    facts = [f"fact number {i} of the article" for i in range(30)]
    for _ in range(300):
        gold = [str(f) for f in rng.choice(facts, size=int(rng.integers(2, 5)), replace=False)]
        chunks = [
            " ".join(rng.choice(facts, size=int(rng.integers(0, 3))))
            if rng.random() < 0.5
            else "filler"
            for _ in range(int(rng.integers(0, 16)))
        ]
        assert official_retrieval(chunks, gold) == reference_retrieval(chunks, gold)


# --- preparing and reading the dataset --------------------------------------------------------


def fake_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    assert repo == "yixuantt/MultiHopRAG" and revision == multihop_rag.REVISION
    target = directory / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / filename, target)
    return target


@pytest.fixture
def adapter(tmp_path: Path) -> MultiHopRagAdapter:
    prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    return multihop_rag.adapter_for(tmp_path / "data", tmp_path / "splits")


def test_prepare_reports_what_it_found_and_freezes_a_split_stratified_by_type(
    tmp_path: Path,
) -> None:
    report = prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    assert (report.documents, report.queries, report.downloaded) == (4, 14, True)
    assert report.per_type == {
        "comparison_query": 4,
        "inference_query": 4,
        "null_query": 3,
        "temporal_query": 3,
    }
    assert report.facts_not_found == 0
    split = load_split(report.split_path)
    assert split.source == {"repo": "yixuantt/MultiHopRAG", "revision": multihop_rag.REVISION}
    assert (len(split.dev), len(split.test)) == (1 + 1 + 1 + 1, 14 - 4)  # 30% of each type, rounded
    again = prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    assert (again.downloaded, again.split_created) == (False, False)


def test_every_type_is_in_both_parts(adapter: MultiHopRagAdapter) -> None:
    for part in ("dev", "test"):
        assert {item.tags[0] for item in adapter.items(part)} == {
            "inference_query",
            "comparison_query",
            "temporal_query",
            "null_query",
        }


def test_a_stratified_split_is_frozen_like_any_other(tmp_path: Path) -> None:
    groups = {f"a{i}": "a" for i in range(10)} | {f"b{i}": "b" for i in range(10)}
    path = tmp_path / "s.json"
    split, created = freeze_split(path, "x", groups, source={"r": "1"}, groups=groups)
    assert created and len(split.dev) == 6
    assert sum(i.startswith("a") for i in split.dev) == 3  # three of each
    assert freeze_split(path, "x", groups, source={"r": "1"}, groups=groups)[1] is False


def test_documents_are_articles_with_their_source_and_date_in_the_title(
    adapter: MultiHopRagAdapter,
) -> None:
    docs = list(adapter.documents())
    first = docs[0]
    assert first.doc_id == "https://example.test/harbor"
    assert first.title == "Harbor deal announced (The Verge, 2023-09-28)"
    assert first.text.startswith("Acme Corp announced a deal to buy Harbor Labs.")
    assert first.metadata["source"] == "The Verge" and first.metadata["category"] == "technology"


def test_items_carry_the_answer_type_and_evidence_spans(adapter: MultiHopRagAdapter) -> None:
    items = {item.id: item for item in adapter.items("all")}
    assert len(items) == 14 and "multihop-0000" in items
    first = items["multihop-0000"]
    assert (first.answer, first.tags, first.answerable) == ("Acme Corp", ("inference_query",), True)
    docs = {d.doc_id: d for d in adapter.documents()}
    spans = [docs[s.doc_id].text[s.start : s.end] for s in first.evidence if s.start is not None]
    assert spans == [
        "Acme Corp announced a deal to buy Harbor Labs.",
        "Analysts expect the deal to close in March.",
    ]
    nulls = [i for i in items.values() if i.tags == ("null_query",)]
    assert len(nulls) == 3 and all(not i.answerable and not i.evidence for i in nulls)
    assert {i.split for i in adapter.items("dev")} == {"dev"}
    assert len(list(adapter.items("dev"))) + len(list(adapter.items("test"))) == 14


def test_the_gold_facts_of_a_question_are_those_the_benchmark_lists(
    adapter: MultiHopRagAdapter,
) -> None:
    first = next(adapter.items("all"))
    assert adapter.facts(first) == [
        "Acme Corp announced a deal to buy Harbor Labs.",
        "Analysts expect the deal to close in March.",
    ]


def test_an_unprepared_dataset_says_how_to_prepare_it(tmp_path: Path) -> None:
    missing = MultiHopRagAdapter(tmp_path / "none", tmp_path / "splits")
    with pytest.raises(ValueError, match="bench prepare multihop-rag"):
        list(missing.documents())


# --- scoring one question ---------------------------------------------------------------------


def answered(text: str) -> Answer:
    return Answer(status="answered", text=text)


def abstained() -> Answer:
    return Answer(status="not_found", text="Not found in the documents.")


def test_an_answered_question_gets_the_official_and_the_strict_score(
    adapter: MultiHopRagAdapter,
) -> None:
    first = next(adapter.items("all"))  # gold: Acme Corp
    assert adapter.score(first, answered("Acme Corp [1]")) == {
        "accuracy": 1.0,
        "strict_accuracy": 1.0,
        "false_abstention": 0.0,
    }
    lenient = adapter.score(first, answered("Zenith Corp [1]"))  # shares "corp" with the gold
    assert (lenient["accuracy"], lenient["strict_accuracy"]) == (1.0, 0.0)
    assert adapter.score(first, abstained()) == {
        "accuracy": 0.0,
        "strict_accuracy": 0.0,
        "false_abstention": 1.0,
    }


def test_a_null_question_is_right_when_the_system_abstains(adapter: MultiHopRagAdapter) -> None:
    null = next(i for i in adapter.items("all") if i.tags == ("null_query",))
    assert adapter.score(null, abstained()) == {
        "accuracy": 1.0,
        "strict_accuracy": 1.0,
        "null_abstained": 1.0,
    }
    # The benchmark's own phrase for "cannot answer" is what its scorer expects of an abstention.
    assert official_correct(ABSTAIN_ANSWER, null.answer)
    assert adapter.score(null, answered("Poseidon [1]")) == {
        "accuracy": 0.0,
        "strict_accuracy": 0.0,
        "null_abstained": 0.0,
    }


def test_a_model_that_says_insufficient_information_itself_is_an_abstention_to_the_official_rule(
    adapter: MultiHopRagAdapter,
) -> None:
    null = next(i for i in adapter.items("all") if i.tags == ("null_query",))
    assert adapter.score(null, answered("Insufficient information."))["accuracy"] == 1.0


def chunk(text: str, n: int = 0) -> ScoredChunk:
    return ScoredChunk(Chunk(f"c{n}", "d", text, text, 0, len(text)), 1.0, "rrf")


def test_retrieval_of_a_question_uses_the_text_of_the_ranked_chunks(
    adapter: MultiHopRagAdapter,
) -> None:
    first = next(adapter.items("all"))
    ranked = [chunk("nothing"), chunk("Acme Corp announced a deal to buy Harbor Labs. More", 1)]
    got = adapter.score_retrieval(first, ranked)
    assert got == {"hits@10": 1.0, "hits@4": 1.0, "map@10": 0.25, "mrr@10": 0.5}
    null = next(i for i in adapter.items("all") if i.tags == ("null_query",))
    assert adapter.score_retrieval(null, ranked) == {}  # nothing to find: the official code skips


# --- picking a sample -------------------------------------------------------------------------


def test_a_sample_is_the_same_whatever_the_order_and_grows_by_adding() -> None:
    ids = [f"multihop-{i:04d}" for i in range(200)]
    five, eight = sample_ids(ids, 5), sample_ids(list(reversed(ids)), 8)
    assert sample_ids(ids, 5) == five and len(five) == 5
    assert five == eight[:5]  # a bigger sample extends a smaller one
    assert sample_ids(ids, 500) == sample_ids(ids, 200)
    assert sample_ids(ids, 0) == []
    with pytest.raises(ValueError, match="negative"):
        sample_ids(ids, -1)


def test_the_prepare_command_reports_counts_per_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(multihop_rag, "hf_fetch", fake_fetch)
    monkeypatch.setenv("RAG__EVAL__SPLITS_DIR", str(tmp_path / "splits"))
    done = CliRunner().invoke(
        app, ["bench", "prepare", "multihop-rag", "--data-dir", str(tmp_path / "data")]
    )
    assert done.exit_code == 0, done.output
    assert "4 documents" in done.output and "14 queries" in done.output
    assert "inference_query" in done.output and "null_query" in done.output
    assert (tmp_path / "splits" / "multihop-rag.json").is_file()
