"""MTRAG (Katsis et al., TACL 2025): 110 human-written multi-turn conversations over four corpora,
converted to 842 tasks, each a conversation turn with the turns before it (design 11.7, 15.1).

Released on GitHub, ``IBM/mt-rag-benchmark`` (Apache-2.0), at a pinned commit. Three kinds of file
are used, all under ``data/benchmarks/mtrag/`` (git-ignored):

* ``mtrag-human/generation_tasks/reference.jsonl``: the 842 tasks (the earlier turns with their
  reference answers, the last question, the reference answer, the answerability);
* ``mtrag-human/retrieval_tasks/<domain>/qrels/dev.tsv``: the passages judged relevant to the
  answerable and partial tasks (the task ID is the query ID);
* ``corpora/passage_level/<domain>.jsonl.zip``: the passages of the four corpora ``clapnq``,
  ``cloud``, ``fiqa`` and ``govt``.

A task is answered given the *reference* earlier turns, as in the paper's evaluation, so tasks do
not depend on one another. The split is frozen per conversation (all the tasks of a conversation in
one part), stratified by domain.

Scoring: retrieval is Recall@5 and nDCG@5 over passages (a passage retrieved twice counts once). The
answer scores are those of the benchmark's ``run_algorithmic.py`` that need no model: ``recall``
(the share of the reference's words in the answer, after the benchmark's normalisation) and
``rouge_l``. Its BERTScore metrics (``BertscoreR``, ``BertKPrec`` and the ``RB_agg`` built on them)
need ``deberta-xlarge-mnli`` and are not computed. An unanswerable task is scored by whether the
system abstained, which stands in for the benchmark's judge-based "I don't know" metric.
"""

from __future__ import annotations

import json
import re
import shutil
import string
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from eval.benchmarks.base import freeze_split, load_split
from eval.benchmarks.beir import Fetch
from eval.metrics import document_relevance, ndcg_at_k, ranked_documents, recall_at_k
from eval.schema import EvalItem, EvidenceSpan
from ragkit.ingest.loaders.plaintext import plaintext_document
from ragkit.models import Answer, Document, ScoredChunk, Turn

NAME = "mtrag"
REPO = "IBM/mt-rag-benchmark"
REVISION = "e0970de1b1207c2a9506adf238e6e1a22037e38a"
SOURCE = {"repo": REPO, "revision": REVISION}
DATA_ROOT = Path("data/benchmarks")
DOMAINS = ("clapnq", "cloud", "fiqa", "govt")
K = 5
_SOURCE_FILE = "source.json"  # written last, so its presence means the download is complete
_MAX_CORPUS_BYTES = 2 * 1024**3  # an archive larger than this once unpacked is refused
_REFERENCE_PATH = "mtrag-human/generation_tasks/reference.jsonl"
_CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_COLLECTION_DOMAIN = (
    ("clapnq", "clapnq"),
    ("ibmcloud", "cloud"),
    ("fiqa", "fiqa"),
    ("govt", "govt"),
)


# --- the benchmark's answer scorers ------------------------------------------------------------


def normalize_text(text: str) -> str:
    """The benchmark's normalisation: lowercase, no punctuation, no articles, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def token_recall(prediction: str, target: str) -> float:
    """The benchmark's ``recall``: the share of the reference's words that the answer has."""
    wanted = normalize_text(target).split()
    common = sum((Counter(normalize_text(prediction).split()) & Counter(wanted)).values())
    return common / len(wanted) if common else 0.0


def _rouge_tokens(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def rouge_l(prediction: str, target: str) -> float:
    """ROUGE-L F-measure, tokenised as the ``rouge_score`` package does, with no stemming."""
    a, b = _rouge_tokens(prediction), _rouge_tokens(target)
    if not a or not b:
        return 0.0
    row = [0] * (len(b) + 1)
    for x in a:
        previous, row = row, [0]
        for j, y in enumerate(b, start=1):
            row.append(previous[j - 1] + 1 if x == y else max(previous[j], row[j - 1]))
    lcs = row[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(b)
    return 2 * precision * recall / (precision + recall)


# --- downloading and preparing -----------------------------------------------------------------


def github_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    """Download one file of a GitHub repository at a pinned commit, to ``directory/filename``."""
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/{filename}"
    target = directory / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=120, follow_redirects=True) as response:
        response.raise_for_status()
        with open(target, "wb") as handle:
            for part in response.iter_bytes():
                handle.write(part)
    return target


def _unpack(archive: Path, target: Path) -> None:
    """The archive's one ``.jsonl`` file, copied to ``target`` (never extracted by its name)."""
    with zipfile.ZipFile(archive) as zipped:
        members = [m for m in zipped.infolist() if m.filename.endswith(".jsonl")]
        if len(members) != 1:
            raise ValueError(f"{archive.name} should hold exactly one .jsonl file")
        if members[0].file_size > _MAX_CORPUS_BYTES:
            raise ValueError(f"{archive.name} unpacks to more than {_MAX_CORPUS_BYTES} bytes")
        with zipped.open(members[0]) as source, open(target, "wb") as handle:
            shutil.copyfileobj(source, handle)


def download(directory: Path, *, fetch: Fetch | None = None) -> bool:
    """Download the tasks, qrels and corpora at the pinned commit unless they are already there;
    returns whether anything was done."""
    marker = directory / _SOURCE_FILE
    wanted = [directory / "reference.jsonl"]
    wanted += [directory / "qrels" / f"{d}.tsv" for d in DOMAINS]
    wanted += [directory / "corpora" / f"{d}.jsonl" for d in DOMAINS]
    if (
        marker.is_file()
        and json.loads(marker.read_text(encoding="utf-8")) == SOURCE
        and all(file.is_file() for file in wanted)
    ):
        return False
    get = fetch or github_fetch
    scratch = directory / "_download"
    marker.unlink(missing_ok=True)
    (directory / "qrels").mkdir(parents=True, exist_ok=True)
    (directory / "corpora").mkdir(parents=True, exist_ok=True)
    shutil.copy(get(REPO, _REFERENCE_PATH, REVISION, scratch), directory / "reference.jsonl")
    for domain in DOMAINS:
        qrels = f"mtrag-human/retrieval_tasks/{domain}/qrels/dev.tsv"
        shutil.copy(get(REPO, qrels, REVISION, scratch), directory / "qrels" / f"{domain}.tsv")
        archive = get(REPO, f"corpora/passage_level/{domain}.jsonl.zip", REVISION, scratch)
        _unpack(archive, directory / "corpora" / f"{domain}.jsonl")
    shutil.rmtree(scratch, ignore_errors=True)
    marker.write_text(json.dumps(SOURCE, indent=1) + "\n", encoding="utf-8")
    return True


def _domain(collection: str) -> str:
    for keyword, domain in _COLLECTION_DOMAIN:
        if keyword in collection:
            return domain
    raise ValueError(f"reference.jsonl names an unknown collection {collection!r}")


class MtragAdapter:
    """The dataset under ``directory`` (see :func:`download`) with its frozen split."""

    name = NAME

    def __init__(self, directory: Path, splits_dir: Path) -> None:
        self.directory = directory
        self.split_path = splits_dir / f"{NAME}.json"
        self._tasks: list[dict[str, Any]] | None = None
        self._qrels: dict[str, dict[str, list[str]]] = {}

    # -- reading --

    def _file(self, relative: str) -> Path:
        path = self.directory / relative
        if not path.is_file():
            raise ValueError(f"{path} not found; run: ragkit bench prepare {NAME}")
        return path

    def _reference(self) -> list[dict[str, Any]]:
        if self._tasks is None:
            tasks: list[dict[str, Any]] = []
            seen: set[str] = set()
            with open(self._file("reference.jsonl"), encoding="utf-8") as handle:
                for number, line in enumerate(handle, start=1):
                    try:
                        task = json.loads(line)
                        task_id = str(task["task_id"])
                        _ = (task["input"][-1]["text"], task["targets"][0]["text"])
                        _ = (task["Answerability"][0], task["Collection"], task["turn"])
                    except (ValueError, KeyError, IndexError, TypeError) as error:
                        raise ValueError(f"reference.jsonl line {number} is not a task") from error
                    if task_id in seen:
                        raise ValueError(f"reference.jsonl: the task {task_id} appears twice")
                    seen.add(task_id)
                    task["_domain"] = _domain(str(task["Collection"]))
                    tasks.append(task)
            self._tasks = tasks
        return self._tasks

    def _judged(self, domain: str) -> dict[str, list[str]]:
        if domain not in self._qrels:
            judged: dict[str, list[str]] = {}
            lines = self._file(f"qrels/{domain}.tsv").read_text(encoding="utf-8").splitlines()
            for line in lines[1:]:
                parts = line.split("\t")
                if len(parts) == 3 and parts[2].strip() not in ("0", ""):
                    judged.setdefault(parts[0], []).append(parts[1])
            self._qrels[domain] = judged
        return self._qrels[domain]

    def domains(self) -> list[str]:
        return [d for d in DOMAINS if any(t["_domain"] == d for t in self._reference())]

    def documents_of(self, domain: str) -> Iterator[Document]:
        """The passages of one corpus, each a document whose title is the passage's title."""
        with open(self._file(f"corpora/{domain}.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                passage = json.loads(line)
                yield plaintext_document(
                    str(passage["_id"]),
                    str(passage.get("text", "")),
                    title=str(passage.get("title", "")),
                    metadata={"benchmark": NAME, "domain": domain},
                )

    def documents(self) -> Iterator[Document]:
        for domain in DOMAINS:
            yield from self.documents_of(domain)

    # -- tasks --

    @staticmethod
    def _conversation(task_id: str) -> str:
        return task_id.split("<::>")[0]

    def conversation_domains(self) -> dict[str, str]:
        return {self._conversation(str(t["task_id"])): str(t["_domain"]) for t in self._reference()}

    def items(self, split: str) -> Iterator[EvalItem]:
        if split not in ("dev", "test", "all"):
            raise ValueError(f"unknown split {split!r}; use dev, test or all")
        if not self.split_path.is_file():
            raise ValueError(f"{self.split_path} not found; run: ragkit bench prepare {NAME}")
        frozen = load_split(self.split_path)
        part = {**dict.fromkeys(frozen.dev, "dev"), **dict.fromkeys(frozen.test, "test")}
        if part.keys() != self.conversation_domains().keys():
            raise ValueError(f"{self.split_path} does not list the same conversations as the data")
        for task in self._reference():
            task_id = str(task["task_id"])
            chosen = part[self._conversation(task_id)]
            if split not in ("all", chosen):
                continue
            kind = str(task["Answerability"][0])
            domain = str(task["_domain"])
            gold = self._judged(domain).get(task_id, [])
            turn = "first_turn" if int(task["turn"]) == 1 else "later_turn"
            yield EvalItem.model_validate(
                {
                    "id": task_id,
                    "benchmark": NAME,
                    "question": str(task["input"][-1]["text"]),
                    "answer": str(task["targets"][0]["text"]),
                    "evidence": tuple(EvidenceSpan(doc_id) for doc_id in gold),
                    "answerable": kind != "UNANSWERABLE",
                    "tags": (turn, domain, kind.lower()),
                    "split": chosen,
                }
            )

    def _task(self, item: EvalItem) -> dict[str, Any]:
        for task in self._reference():
            if task["task_id"] == item.id:
                return task
        raise ValueError(f"{item.id} is not a task of {NAME}")

    def domain_of(self, item: EvalItem) -> str:
        return item.tags[1]

    def history(self, item: EvalItem) -> list[Turn]:
        """The reference turns before the task's question: each question with its answer."""
        earlier = self._task(item)["input"][:-1]
        return [
            Turn(str(q["text"]), str(a["text"]), ())
            for q, a in zip(earlier[0::2], earlier[1::2], strict=True)
        ]

    # -- scoring --

    def score(self, item: EvalItem, answer: Answer) -> dict[str, float]:
        """An unanswerable task is right when the system abstains. Any other task gets the
        benchmark's ``recall`` and ``rouge_l`` of the answer, without its citation marks,
        against the reference (0 for an abstention, which is also counted in
        ``false_abstention``)."""
        abstained = answer.status == "not_found"
        if not item.answerable:
            return {"null_abstained": float(abstained)}
        if abstained:
            return {"recall": 0.0, "rouge_l": 0.0, "false_abstention": 1.0}
        text = _CITATION.sub(" ", answer.text)  # the reference has no citation marks
        return {
            "recall": token_recall(text, item.answer),
            "rouge_l": rouge_l(text, item.answer),
            "false_abstention": 0.0,
        }

    def score_retrieval(self, item: EvalItem, retrieved: Sequence[ScoredChunk]) -> dict[str, float]:
        """Recall@5 and nDCG@5 over passages; none for tasks with no judged passage."""
        if not item.evidence:
            return {}
        relevance = document_relevance(item.evidence)
        ranked = ranked_documents(retrieved)
        return {
            f"recall@{K}": recall_at_k(ranked, relevance, K),
            f"ndcg@{K}": ndcg_at_k(ranked, relevance, K),
        }


def adapter_for(
    data_root: Path = DATA_ROOT, splits_dir: Path = Path("eval/splits")
) -> MtragAdapter:
    return MtragAdapter(data_root / NAME, splits_dir)


@dataclass(frozen=True)
class PrepareReport:
    name: str
    source: dict[str, str]
    downloaded: bool
    conversations: int
    tasks: int
    per_domain: dict[str, int]
    per_answerability: dict[str, int]
    first_turns: int
    later_turns: int
    passages: dict[str, int]
    judged_missing: int  # judged passages that are not in their corpus
    dev: int  # conversations
    test: int
    split_path: Path
    split_created: bool


def prepare(
    data_root: Path = DATA_ROOT,
    splits_dir: Path = Path("eval/splits"),
    *,
    fetch: Fetch | None = None,
) -> PrepareReport:
    """Download the dataset, check it, and freeze (or verify) its split of whole conversations,
    stratified by domain."""
    directory = data_root / NAME
    downloaded = download(directory, fetch=fetch)
    adapter = MtragAdapter(directory, splits_dir)
    tasks = adapter._reference()
    passages: dict[str, set[str]] = {}
    for domain in DOMAINS:
        passages[domain] = {d.doc_id for d in adapter.documents_of(domain)}
    missing = sum(
        doc not in passages[str(t["_domain"])]
        for t in tasks
        for doc in adapter._judged(str(t["_domain"])).get(str(t["task_id"]), [])
    )
    conversations = adapter.conversation_domains()
    split, created = freeze_split(
        adapter.split_path, NAME, conversations, source=SOURCE, groups=conversations
    )
    return PrepareReport(
        name=NAME,
        source=dict(SOURCE),
        downloaded=downloaded,
        conversations=len(conversations),
        tasks=len(tasks),
        per_domain=dict(sorted(Counter(str(t["_domain"]) for t in tasks).items())),
        per_answerability=dict(sorted(Counter(str(t["Answerability"][0]) for t in tasks).items())),
        first_turns=sum(int(t["turn"]) == 1 for t in tasks),
        later_turns=sum(int(t["turn"]) != 1 for t in tasks),
        passages={d: len(p) for d, p in passages.items()},
        judged_missing=missing,
        dev=len(split.dev),
        test=len(split.test),
        split_path=adapter.split_path,
        split_created=created,
    )
