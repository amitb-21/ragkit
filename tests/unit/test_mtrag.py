"""MTRAG: the adapter, the conversation-level split and the official algorithmic scorers.

The reference functions are the answer scorers of the benchmark's repository,
https://github.com/IBM/mt-rag-benchmark (``scripts/evaluation/run_algorithmic.py``, Apache-2.0, read
on 2026-12-06), reproduced here only to compare our scorers with them on random input.
"""

from __future__ import annotations

import re
import shutil
import string
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from eval.benchmarks import mtrag
from eval.benchmarks.base import load_split
from eval.benchmarks.mtrag import (
    DOMAINS,
    MtragAdapter,
    normalize_text,
    prepare,
    rouge_l,
    token_recall,
)
from ragkit.cli import app
from ragkit.models import Answer, Chunk, ScoredChunk, Turn

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "mtrag"


# --- the official code, for comparison -------------------------------------------------------


def reference_normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(x for x in text.split() if x)


def reference_recall(prediction: str, target: str) -> float:
    prediction_tokens = reference_normalize(prediction).split()
    target_tokens = reference_normalize(target).split()
    common = sum((Counter(prediction_tokens) & Counter(target_tokens)).values())
    if common == 0:
        return 0
    return 1.0 * common / len(target_tokens)


def test_the_answer_recall_agrees_with_the_official_code_on_random_text() -> None:
    rng = np.random.default_rng(5)
    words = ["The", "a", "Bridge,", "opened", "in", "1932.", "river", "An", "Alder", "x-y", ""]
    for _ in range(400):
        prediction = " ".join(rng.choice(words, size=int(rng.integers(0, 9))))
        target = " ".join(rng.choice(words, size=int(rng.integers(0, 9))))
        assert token_recall(prediction, target) == reference_recall(prediction, target)
        assert normalize_text(prediction) == reference_normalize(prediction)


def test_recall_is_the_share_of_the_reference_words_the_answer_has() -> None:
    assert token_recall("The bridge opened in 1932.", "It opened in 1932") == pytest.approx(3 / 4)
    assert token_recall("nothing alike", "bridge") == 0.0
    assert token_recall("", "bridge") == 0.0


def test_rouge_l_is_the_f_measure_of_the_longest_common_subsequence() -> None:
    assert rouge_l("the cat sat", "the cat sat on the mat") == pytest.approx(2 / 3)
    assert rouge_l("a b c d", "a b c d") == 1.0
    assert rouge_l("b a", "a b") == pytest.approx(0.5)  # LCS of 1 of 2 words each way
    assert rouge_l("Hello, World!", "hello world") == 1.0  # lowercased, punctuation ignored
    assert rouge_l("", "hello") == 0.0 and rouge_l("hello", "") == 0.0


def test_rouge_l_agrees_with_the_rouge_score_package() -> None:
    scorer_module = pytest.importorskip("rouge_score.rouge_scorer")
    scorer = scorer_module.RougeScorer(["rougeL"], use_stemmer=False)
    rng = np.random.default_rng(9)
    words = ["bridge", "opened", "river", "Alder", "in", "1932", "and", "the", "paint"]
    for _ in range(200):
        a = " ".join(rng.choice(words, size=int(rng.integers(1, 12))))
        b = " ".join(rng.choice(words, size=int(rng.integers(1, 12))))
        assert rouge_l(a, b) == pytest.approx(scorer.score(b, a)["rougeL"].fmeasure)


# --- preparing and reading the data -----------------------------------------------------------

PATHS = {
    "mtrag-human/generation_tasks/reference.jsonl": "reference.jsonl",
    **{f"mtrag-human/retrieval_tasks/{d}/qrels/dev.tsv": f"qrels/{d}.tsv" for d in DOMAINS},
}


def fake_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    assert repo == "IBM/mt-rag-benchmark" and revision == mtrag.REVISION
    target = directory / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if filename in PATHS:
        shutil.copy(FIXTURES / PATHS[filename], target)
    else:
        domain = Path(filename).name.removesuffix(".jsonl.zip")
        assert filename == f"corpora/passage_level/{domain}.jsonl.zip" and domain in DOMAINS
        with zipfile.ZipFile(target, "w") as archive:
            archive.write(FIXTURES / "corpora" / f"{domain}.jsonl", f"{domain}.jsonl")
    return target


@pytest.fixture
def adapter(tmp_path: Path) -> MtragAdapter:
    prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    return mtrag.adapter_for(tmp_path / "data", tmp_path / "splits")


def test_prepare_reports_what_it_found_and_freezes_a_split_of_whole_conversations(
    tmp_path: Path,
) -> None:
    report = prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    assert (report.conversations, report.tasks, report.downloaded) == (8, 20, True)
    assert report.per_domain == {"clapnq": 5, "cloud": 5, "fiqa": 5, "govt": 5}
    assert report.per_answerability == {"ANSWERABLE": 12, "PARTIAL": 4, "UNANSWERABLE": 4}
    assert (report.first_turns, report.later_turns) == (8, 12)
    assert report.passages == dict.fromkeys(DOMAINS, 4)
    assert report.judged_missing == 0
    split = load_split(report.split_path)
    assert split.source == {"repo": "IBM/mt-rag-benchmark", "revision": mtrag.REVISION}
    assert len(split.dev) + len(split.test) == 8 and set(split.dev).isdisjoint(split.test)
    again = prepare(tmp_path / "data", tmp_path / "splits", fetch=fake_fetch)
    assert (again.downloaded, again.split_created) == (False, False)


def test_all_the_tasks_of_a_conversation_are_in_the_same_part(adapter: MtragAdapter) -> None:
    parts: dict[str, set[str]] = {}
    for part in ("dev", "test"):
        for item in adapter.items(part):
            parts.setdefault(item.id.split("<::>")[0], set()).add(item.split)
    assert all(len(found) == 1 for found in parts.values()) and len(parts) == 8
    assert len(list(adapter.items("dev"))) + len(list(adapter.items("test"))) == 20
    assert len(list(adapter.items("all"))) == 20


def test_every_domain_is_in_both_parts(adapter: MtragAdapter) -> None:
    for part in ("dev", "test"):
        assert {i.tags[1] for i in adapter.items(part)} == set(DOMAINS)


def test_a_task_is_the_last_question_with_the_turns_before_it_as_history(
    adapter: MtragAdapter,
) -> None:
    items = {item.id: item for item in adapter.items("all")}
    first, second = items["clapnqconv0<::>1"], items["clapnqconv0<::>2"]
    assert first.question == "What is the zephyr bridge opening year?"
    assert adapter.history(first) == []
    assert second.question == "And what else does it say about that?"
    assert adapter.history(second) == [Turn(first.question, "The zephyr bridge answer 0 one.", ())]
    third = items["clapnqconv0<::>3"]
    assert [t.question for t in adapter.history(third)] == [first.question, second.question]
    assert second.answer == "The zephyr bridge answer 0 two."


def test_tasks_carry_their_turn_domain_and_answerability(adapter: MtragAdapter) -> None:
    items = {item.id: item for item in adapter.items("all")}
    assert items["clapnqconv0<::>1"].tags == ("first_turn", "clapnq", "answerable")
    assert items["fiqaconv0<::>2"].tags == ("later_turn", "fiqa", "answerable")
    assert items["govtconv1<::>2"].tags == ("later_turn", "govt", "partial")
    assert items["cloudconv0<::>3"].tags == ("later_turn", "cloud", "unanswerable")
    assert not items["cloudconv0<::>3"].answerable and not items["cloudconv0<::>3"].evidence
    assert items["cloudconv0<::>1"].answerable
    assert adapter.domain_of(items["govtconv1<::>2"]) == "govt"


def test_the_gold_passages_are_the_qrels(adapter: MtragAdapter) -> None:
    items = {item.id: item for item in adapter.items("all")}
    assert [s.doc_id for s in items["fiqaconv0<::>2"].evidence] == ["fiqa-p1", "fiqa-p3"]
    assert all(s.start is None for s in items["fiqaconv0<::>2"].evidence)


def test_the_corpus_of_a_domain_is_its_passages_with_their_titles(adapter: MtragAdapter) -> None:
    passages = list(adapter.documents_of("cloud"))
    assert [d.doc_id for d in passages] == [f"cloud-p{i}" for i in range(1, 5)]
    assert passages[0].title == "cloudctl login"
    assert passages[0].text.startswith("Run cloudctl login")
    assert len(list(adapter.documents())) == 16
    assert adapter.domains() == list(DOMAINS)


def test_an_unprepared_dataset_says_how_to_prepare_it(tmp_path: Path) -> None:
    missing = MtragAdapter(tmp_path / "none", tmp_path / "splits")
    with pytest.raises(ValueError, match="bench prepare mtrag"):
        list(missing.items("dev"))


# --- scoring one task -------------------------------------------------------------------------


def answered(text: str) -> Answer:
    return Answer(status="answered", text=text)


def abstained() -> Answer:
    return Answer(status="not_found", text="Not found in the documents.")


def test_an_answerable_task_gets_recall_and_rouge_against_the_reference(
    adapter: MtragAdapter,
) -> None:
    item = next(i for i in adapter.items("all") if i.id == "clapnqconv0<::>1")
    exact = adapter.score(item, answered("The zephyr bridge answer 0 one. [1]"))
    assert exact == {"recall": 1.0, "rouge_l": 1.0, "false_abstention": 0.0}  # [1] is not text
    none = adapter.score(item, answered("Something unrelated entirely."))
    assert (none["recall"], none["rouge_l"]) == (0.0, 0.0)
    gone = adapter.score(item, abstained())
    assert gone == {"recall": 0.0, "rouge_l": 0.0, "false_abstention": 1.0}


def test_an_unanswerable_task_is_right_only_when_the_system_abstains(
    adapter: MtragAdapter,
) -> None:
    item = next(i for i in adapter.items("all") if i.id == "cloudconv0<::>3")
    assert adapter.score(item, abstained()) == {"null_abstained": 1.0}
    assert adapter.score(item, answered("It was Bob [1]."))["null_abstained"] == 0.0


def chunk(doc: str, n: int) -> ScoredChunk:
    return ScoredChunk(Chunk(f"{doc}#{n}", doc, "text", "text", 0, 4), 1.0, "rrf")


def test_retrieval_is_recall_and_ndcg_at_five_over_passages_not_chunks(
    adapter: MtragAdapter,
) -> None:
    item = next(i for i in adapter.items("all") if i.id == "fiqaconv0<::>2")  # gold p1 and p3
    ranked = [chunk("fiqa-p2", 0), chunk("fiqa-p2", 1), chunk("fiqa-p1", 0), chunk("fiqa-p4", 0)]
    got = adapter.score_retrieval(item, ranked)
    assert got["recall@5"] == 0.5  # p2 counted once, p1 at rank 2, p3 missing
    dcg = 1 / np.log2(3)
    idcg = 1 + 1 / np.log2(3)
    assert got["ndcg@5"] == pytest.approx(dcg / idcg)
    assert set(got) == {"recall@5", "ndcg@5"}
    perfect = adapter.score_retrieval(item, [chunk("fiqa-p3", 0), chunk("fiqa-p1", 0)])
    assert perfect == {"recall@5": 1.0, "ndcg@5": 1.0}
    assert adapter.score_retrieval(item, []) == {"recall@5": 0.0, "ndcg@5": 0.0}


def test_a_task_with_nothing_to_find_has_no_retrieval_score(adapter: MtragAdapter) -> None:
    item = next(i for i in adapter.items("all") if i.id == "cloudconv0<::>3")
    assert adapter.score_retrieval(item, [chunk("cloud-p1", 0)]) == {}


def test_the_prepare_command_reports_counts_per_domain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mtrag, "github_fetch", fake_fetch)
    monkeypatch.setenv("RAG__EVAL__SPLITS_DIR", str(tmp_path / "splits"))
    done = CliRunner().invoke(
        app, ["bench", "prepare", "mtrag", "--data-dir", str(tmp_path / "data")]
    )
    assert done.exit_code == 0, done.output
    assert "8 conversations" in done.output and "20 tasks" in done.output
    for domain in DOMAINS:
        assert domain in done.output
    assert "first turns: 8" in done.output and "later turns: 12" in done.output
    assert (tmp_path / "splits" / "mtrag.json").is_file()
