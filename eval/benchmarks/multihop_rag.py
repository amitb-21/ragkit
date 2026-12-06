"""MultiHop-RAG (Tang and Yang, 2024; arXiv:2401.15391): 609 news articles and 2,556 questions that
need evidence from two to four of them (design 15.1).

Hugging Face ``yixuantt/MultiHopRAG`` holds ``corpus.json`` (articles with title, author, source,
category, published_at, url and body) and ``MultiHopRAG.json`` (query, answer, question_type and an
evidence list whose entries repeat the article's fields and add the ``fact``, the passage that
supports the answer). Both are downloaded at a pinned commit into ``data/`` (git-ignored). The
dataset is ODC-By.

Question types: ``inference_query``, ``comparison_query`` and ``temporal_query`` have answers (most
comparison and temporal answers are Yes or No); ``null_query`` has no answer in the corpus and the
gold answer "Insufficient information.".

Scoring follows the benchmark's own code (https://github.com/yixuantt/MultiHop-RAG, read on
2026-12-06), not a stricter rule of our own:

* **Answers** (``qa_evaluate.py``): a prediction is correct if, after lowercasing, it shares at
  least one whitespace-separated word with the gold answer. Nothing else is normalised, null
  questions are scored by the same rule, and the score is the share of correct questions overall
  and per type. This is lenient (the prediction "Sam Altman" is correct for "Sam Bankman-Fried"),
  which is why a stricter ``strict_accuracy`` is recorded next to it.
* **Retrieval** (``retrieval_evaluate.py``): the first ten retrieved chunks are checked for the gold
  facts; a chunk is a hit if it contains a gold fact as a substring (spaces and newlines removed on
  both sides). Hits@10, Hits@4, MAP@10 and MRR@10, over the questions that have evidence.

Adaptations, all forced by this system answering differently from the benchmark's prompt: the
system's abstention (``NOT_FOUND``) is scored as the benchmark's phrase "Insufficient Information";
citation markers ``[n]`` are ignored by the strict rule only; and every chunk's title carries the
article's source and date, as the benchmark's own chunks carry their metadata.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.benchmarks.base import freeze_split, load_split
from eval.benchmarks.beir import Fetch, hf_fetch
from eval.schema import EvalItem, EvidenceSpan
from ragkit.ingest.loaders.plaintext import plaintext_document
from ragkit.ingest.normalize import normalize_text
from ragkit.models import Answer, Document, ScoredChunk

NAME = "multihop-rag"
REPO = "yixuantt/MultiHopRAG"
REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
SOURCE = {"repo": REPO, "revision": REVISION}
DATA_ROOT = Path("data/benchmarks")
FILES = ("corpus.json", "MultiHopRAG.json")
_SOURCE_FILE = "source.json"  # written last, so its presence means the download is complete

NULL_TYPE = "null_query"
ABSTAIN_ANSWER = "Insufficient Information"  # what the benchmark's own prompt asks the model to say

_ARTICLE_FIELDS = ("title", "body", "url", "source", "published_at", "category")
_CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_WORD = re.compile(r"\w+")


# --- the official scorers ---------------------------------------------------------------------


def extract_answer(text: str) -> str:
    """The benchmark's answer extraction: the quoted answer after 'The answer to the question is',
    or the whole text."""
    match = re.search(r'The answer to the question is "(.*?)"', text)
    return match.group(1) if match else text


def official_correct(prediction: str, gold: str) -> bool:
    """The benchmark's rule: one shared whitespace-separated word, after lowercasing."""
    shared = set(extract_answer(prediction).lower().split()) & set(gold.lower().split())
    return bool(shared)


def _words(text: str) -> list[str]:
    return _WORD.findall(_CITATION.sub(" ", text).lower())


def strict_correct(prediction: str, gold: str) -> bool:
    """Our stricter rule: the gold answer appears in the prediction as whole words, in order,
    ignoring case, punctuation and citation markers."""
    answer, wanted = _words(prediction), _words(gold)
    if not wanted:
        return False
    size = len(wanted)
    return any(answer[i : i + size] == wanted for i in range(len(answer) - size + 1))


def official_retrieval(chunks: Sequence[str], gold_facts: Sequence[str]) -> dict[str, float]:
    """Hits@10, Hits@4, MAP@10 and MRR@10 of one question, as the benchmark computes them: only
    the first ten chunks count; a chunk is a hit if it contains a gold fact; the precision at a
    hit's rank counts the facts it adds."""
    gold = [fact.replace(" ", "").replace("\n", "") for fact in gold_facts]
    ranked = [chunk.replace(" ", "").replace("\n", "") for chunk in chunks[:10]]
    found: list[str] = []
    precision_sum = 0.0
    first: int | None = None
    for rank, chunk in enumerate(ranked, start=1):
        if not any(fact in chunk for fact in gold):
            continue
        if first is None:
            first = rank
        added = 0
        for fact in gold:
            if fact in chunk and fact not in found:
                added += 1
                found.append(fact)
        precision_sum += added / rank
    return {
        "hits@10": float(first is not None),
        "hits@4": float(first is not None and first <= 4),
        "map@10": precision_sum / min(len(gold), 10),
        "mrr@10": 1 / first if first else 0.0,
    }


# --- downloading and preparing ----------------------------------------------------------------


def download(directory: Path, *, fetch: Fetch | None = None) -> bool:
    """Download both files at the pinned revision unless they are already there; returns whether
    anything was done."""
    marker = directory / _SOURCE_FILE
    if (
        marker.is_file()
        and json.loads(marker.read_text(encoding="utf-8")) == SOURCE
        and all((directory / name).is_file() for name in FILES)
    ):
        return False
    get = fetch or hf_fetch
    directory.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    for name in FILES:
        get(REPO, name, REVISION, directory)
    marker.write_text(json.dumps(SOURCE, indent=1) + "\n", encoding="utf-8")
    return True


class MultiHopRagAdapter:
    """The dataset under ``directory`` (see :func:`download`) with its frozen split."""

    name = NAME

    def __init__(self, directory: Path, splits_dir: Path) -> None:
        self.directory = directory
        self.split_path = splits_dir / f"{NAME}.json"
        self._documents: dict[str, Document] | None = None
        self._queries: list[dict[str, Any]] | None = None

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self.directory / name
        if not path.is_file():
            raise ValueError(f"{path} not found; run: ragkit bench prepare {NAME}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from error
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ValueError(f"{path} must hold a list of objects")
        return data

    def _articles(self) -> dict[str, Document]:
        if self._documents is None:
            documents: dict[str, Document] = {}
            for number, record in enumerate(self._read("corpus.json")):
                missing = [f for f in _ARTICLE_FIELDS if not record.get(f)]
                if missing:
                    raise ValueError(f"corpus.json: article {number} has no {', '.join(missing)}")
                url = str(record["url"])
                if url in documents:
                    raise ValueError(f"corpus.json: the URL {url} appears twice")
                day = str(record["published_at"])[:10]
                # The source and date travel with every chunk, as the benchmark's chunks carry
                # their metadata: many questions ask who reported what, and when.
                title = f"{record['title']} ({record['source']}, {day})"
                documents[url] = plaintext_document(
                    url,
                    str(record["body"]),
                    title=title,
                    metadata={
                        "benchmark": NAME,
                        "source": record["source"],
                        "category": record["category"],
                        "author": record.get("author"),
                        "published_at": record["published_at"],
                        "url": url,
                    },
                )
            self._documents = documents
        return self._documents

    def documents(self) -> Iterator[Document]:
        yield from self._articles().values()

    def _questions(self) -> list[dict[str, Any]]:
        if self._queries is None:
            records = self._read("MultiHopRAG.json")
            for number, record in enumerate(records):
                missing = [f for f in ("query", "answer", "question_type") if f not in record]
                if missing or not isinstance(record.get("evidence_list", []), list):
                    what = ", ".join(missing) or "a list evidence_list"
                    raise ValueError(f"MultiHopRAG.json: question {number} lacks {what}")
            self._queries = records
        return self._queries

    @staticmethod
    def _id(number: int) -> str:
        return f"multihop-{number:04d}"

    def query_types(self) -> dict[str, str]:
        """Question ID to question type, for every question."""
        return {self._id(n): str(q["question_type"]) for n, q in enumerate(self._questions())}

    def facts(self, item: EvalItem) -> list[str]:
        """The gold facts the benchmark lists for a question, in its order."""
        number = int(item.id.rsplit("-", 1)[1])
        return [str(e["fact"]) for e in self._questions()[number].get("evidence_list", [])]

    def facts_not_found(self) -> int:
        """Gold facts that are not a substring of their article (after our text normalisation)."""
        articles = self._articles()
        missing = 0
        for question in self._questions():
            for evidence in question.get("evidence_list", []):
                article = articles.get(str(evidence.get("url")))
                fact = normalize_text(str(evidence["fact"]))
                missing += article is None or fact not in article.text
        return missing

    def _spans(self, evidence: list[dict[str, Any]]) -> tuple[EvidenceSpan, ...]:
        articles = self._articles()
        spans: list[EvidenceSpan] = []
        for entry in evidence:
            url = str(entry["url"])
            article = articles.get(url)
            if article is None:
                raise ValueError(
                    f"MultiHopRAG.json cites an article that is not in the corpus: {url}"
                )
            fact = normalize_text(str(entry["fact"]))
            start = article.text.find(fact) if fact else -1
            spans.append(
                EvidenceSpan(url, start, start + len(fact)) if start >= 0 else EvidenceSpan(url)
            )
        return tuple(spans)

    def items(self, split: str) -> Iterator[EvalItem]:
        if split not in ("dev", "test", "all"):
            raise ValueError(f"unknown split {split!r}; use dev, test or all")
        if not self.split_path.is_file():
            raise ValueError(f"{self.split_path} not found; run: ragkit bench prepare {NAME}")
        frozen = load_split(self.split_path)
        questions = self._questions()
        part = {**dict.fromkeys(frozen.dev, "dev"), **dict.fromkeys(frozen.test, "test")}
        if part.keys() != {self._id(n) for n in range(len(questions))}:
            raise ValueError(f"{self.split_path} does not list the same questions as the data")
        for number, question in enumerate(questions):
            item_id = self._id(number)
            if split not in ("all", part[item_id]):
                continue
            kind = str(question["question_type"])
            yield EvalItem.model_validate(
                {
                    "id": item_id,
                    "benchmark": NAME,
                    "question": str(question["query"]),
                    "answer": str(question["answer"]),
                    "evidence": self._spans(question.get("evidence_list", [])),
                    "answerable": kind != NULL_TYPE,
                    "tags": (kind,),
                    "split": part[item_id],
                }
            )

    def score(self, item: EvalItem, answer: Answer) -> dict[str, float]:
        """The answer's scores: ``accuracy`` is the benchmark's own rule, ``strict_accuracy`` ours.
        A system abstention is scored as the benchmark's abstention phrase. A null question also
        gets ``null_abstained``, any other question ``false_abstention``."""
        abstained = answer.status == "not_found"
        prediction = ABSTAIN_ANSWER if abstained else answer.text
        official = official_correct(prediction, item.answer)
        if not item.answerable:
            return {
                "accuracy": float(official),
                "strict_accuracy": float(abstained),  # nothing to find: right only by abstaining
                "null_abstained": float(abstained),
            }
        strict = not abstained and strict_correct(answer.text, item.answer)
        return {
            "accuracy": float(official),
            "strict_accuracy": float(strict),
            "false_abstention": float(abstained),
        }

    def score_retrieval(self, item: EvalItem, retrieved: Sequence[ScoredChunk]) -> dict[str, float]:
        """The benchmark's retrieval scores of the ranked chunks; none for null questions, which
        its code skips."""
        if not item.answerable:
            return {}
        facts = [normalize_text(fact) for fact in self.facts(item)]
        return official_retrieval([r.chunk.text for r in retrieved], facts)


def adapter_for(
    data_root: Path = DATA_ROOT, splits_dir: Path = Path("eval/splits")
) -> MultiHopRagAdapter:
    return MultiHopRagAdapter(data_root / NAME, splits_dir)


@dataclass(frozen=True)
class PrepareReport:
    name: str
    source: dict[str, str]
    downloaded: bool
    documents: int
    queries: int
    per_type: dict[str, int]
    facts: int
    facts_not_found: int
    dev: int
    test: int
    split_path: Path
    split_created: bool


def prepare(
    data_root: Path = DATA_ROOT,
    splits_dir: Path = Path("eval/splits"),
    *,
    fetch: Fetch | None = None,
) -> PrepareReport:
    """Download the dataset, check it, and freeze (or verify) its dev/test split, stratified by
    question type."""
    directory = data_root / NAME
    downloaded = download(directory, fetch=fetch)
    adapter = MultiHopRagAdapter(directory, splits_dir)
    documents = sum(1 for _ in adapter.documents())
    types = adapter.query_types()
    per_type: dict[str, int] = {}
    for kind in types.values():
        per_type[kind] = per_type.get(kind, 0) + 1
    split, created = freeze_split(adapter.split_path, NAME, types, source=SOURCE, groups=types)
    return PrepareReport(
        name=NAME,
        source=dict(SOURCE),
        downloaded=downloaded,
        documents=documents,
        queries=len(types),
        per_type=dict(sorted(per_type.items())),
        facts=sum(len(q.get("evidence_list", [])) for q in adapter._questions()),
        facts_not_found=adapter.facts_not_found(),
        dev=len(split.dev),
        test=len(split.test),
        split_path=adapter.split_path,
        split_created=created,
    )
