"""BEIR datasets (SciFact, NFCorpus, FiQA): download, convert, and adapt (design 15.2).

Hugging Face holds each corpus and its queries as Parquet in ``BeIR/<name>`` and the relevance
judgments as TSV in ``BeIR/<name>-qrels``, both pinned to a commit here. They are converted once
into the classic BEIR layout under ``data/`` (git-ignored)::

    corpus.jsonl   {"_id", "title", "text"}
    queries.jsonl  {"_id", "text"}
    qrels.tsv      query-id, corpus-id, score    (the benchmark's test judgments)

The evaluation queries are those with at least one positive judgment in ``qrels.tsv``. BEIR judges
whole documents, so evidence has no spans. All three datasets are CC BY-SA 4.0.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.benchmarks.base import freeze_split, load_split
from eval.schema import EvalItem, EvidenceSpan
from ragkit.ingest.loaders.plaintext import plaintext_document
from ragkit.models import Answer, Document

DATA_ROOT = Path("data/benchmarks")
_QRELS_HEADER = ["query-id", "corpus-id", "score"]
_SOURCE = "source.json"  # written last, so its presence means the conversion is complete


@dataclass(frozen=True)
class BeirDataset:
    repo: str
    revision: str
    qrels_repo: str
    qrels_revision: str

    def source(self) -> dict[str, str]:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "qrels_repo": self.qrels_repo,
            "qrels_revision": self.qrels_revision,
        }


def _dataset(name: str, revision: str, qrels_revision: str) -> BeirDataset:
    return BeirDataset(f"BeIR/{name}", revision, f"BeIR/{name}-qrels", qrels_revision)


DATASETS = {
    "beir-scifact": _dataset(
        "scifact",
        "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
    ),
    "beir-nfcorpus": _dataset(
        "nfcorpus",
        "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
    ),
    "beir-fiqa": _dataset(
        "fiqa",
        "979c07a7cb5ccc6ca009792241fa1250b98055dd",
        "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
    ),
}

# (repository, file, revision, directory to download into) -> local path
Fetch = Callable[[str, str, str, Path], Path]


def hf_fetch(repo: str, filename: str, revision: str, directory: Path) -> Path:
    """Download one file of a Hugging Face dataset repository at a pinned commit."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            revision=revision,
            repo_type="dataset",
            local_dir=directory,
        )
    )


def _write_atomically(target: Path, lines: Iterator[str]) -> None:
    temp = target.with_name(target.name + ".tmp")
    with open(temp, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)
    temp.replace(target)


def _parquet_to_jsonl(source: Path, target: Path, fields: tuple[str, ...]) -> None:
    import pyarrow.parquet as pq  # needs the 'eval' extra

    def lines() -> Iterator[str]:
        for batch in pq.ParquetFile(source).iter_batches(columns=list(fields)):
            for row in batch.to_pylist():
                yield json.dumps({key: row[key] or "" for key in fields}, ensure_ascii=False) + "\n"

    _write_atomically(target, lines())


def download(dataset: BeirDataset, directory: Path, *, fetch: Fetch | None = None) -> bool:
    """Download and convert ``dataset`` into ``directory`` unless that revision is already there;
    returns whether anything was done."""
    marker = directory / _SOURCE
    files = [directory / name for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")]
    if (
        marker.is_file()
        and json.loads(marker.read_text(encoding="utf-8")) == dataset.source()
        and all(file.is_file() for file in files)
    ):
        return False
    get = fetch or hf_fetch
    directory.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    raw = directory / "raw"
    for kind, fields in (("corpus", ("_id", "title", "text")), ("queries", ("_id", "text"))):
        parquet = get(
            dataset.repo, f"{kind}/{kind}-00000-of-00001.parquet", dataset.revision, raw / "data"
        )
        _parquet_to_jsonl(parquet, directory / f"{kind}.jsonl", fields)
    qrels = get(dataset.qrels_repo, "test.tsv", dataset.qrels_revision, raw / "qrels")
    text = qrels.read_text(encoding="utf-8")
    _write_atomically(directory / "qrels.tsv", iter(text.splitlines(keepends=True)))
    marker.write_text(json.dumps(dataset.source(), indent=1) + "\n", encoding="utf-8")
    return True


class BeirAdapter:
    """One BEIR dataset in the classic layout under ``directory``."""

    def __init__(self, name: str, directory: Path, splits_dir: Path) -> None:
        self.name = name
        self.directory = directory
        self.split_path = splits_dir / f"{name}.json"

    def _file(self, name: str) -> Path:
        path = self.directory / name
        if not path.is_file():
            raise ValueError(f"{path} not found; run: ragkit bench prepare {self.name}")
        return path

    def _records(self, name: str) -> Iterator[dict[str, Any]]:
        """The JSON lines of a file, each with a unique ``_id``."""
        path = self._file(name)
        seen: set[str] = set()
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    key = str(record["_id"])
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"{path}: line {number} is not a JSON object with an _id ({error})"
                    ) from error
                if key in seen:
                    raise ValueError(f"{path}: the ID {key!r} appears twice")
                seen.add(key)
                yield record

    def documents(self) -> Iterator[Document]:
        for record in self._records("corpus.jsonl"):
            title = record.get("title") or ""
            # A document with only a title would yield no chunk and could never be retrieved.
            text = record.get("text") or title
            yield plaintext_document(
                str(record["_id"]),
                text,
                title=title,
                metadata={"source": self.name, "benchmark": self.name},
            )

    def judgments(self) -> dict[str, dict[str, int]]:
        """Query ID to ``{document ID: score}``, as listed (zero scores included)."""
        path = self._file("qrels.tsv")
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].split("\t") != _QRELS_HEADER:
            raise ValueError(f"{path}: the header must be {' / '.join(_QRELS_HEADER)}")
        judged: dict[str, dict[str, int]] = {}
        for number, line in enumerate(lines[1:], start=2):
            if not line.strip():
                continue
            try:
                query, document, score = line.split("\t")
                judged.setdefault(query, {})[document] = int(score)
            except ValueError as error:
                raise ValueError(f"{path}: line {number} is not query, document, score") from error
        return judged

    def _questions(self) -> dict[str, str]:
        return {str(r["_id"]): str(r.get("text") or "") for r in self._records("queries.jsonl")}

    def _evaluated(self) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
        """Question texts, and the positive judgments of every query that has any."""
        questions = self._questions()
        judged = self.judgments()
        unknown = sorted(judged.keys() - questions.keys())
        if unknown:
            raise ValueError(f"qrels.tsv judges unknown queries, for example {unknown[0]!r}")
        positive = {
            query: {doc: score for doc, score in scores.items() if score > 0}
            for query, scores in judged.items()
        }
        return questions, {query: scores for query, scores in positive.items() if scores}

    def query_ids(self) -> list[str]:
        """The evaluation queries: those with at least one relevant document."""
        return sorted(self._evaluated()[1])

    def items(self, split: str) -> Iterator[EvalItem]:
        """The items of ``dev``, ``test`` or ``all``; each says which part it belongs to.

        ``all`` is only for reproducing a published number (step 2.3), never for decisions.
        """
        if split not in ("dev", "test", "all"):
            raise ValueError(f"unknown split {split!r}; use dev, test or all")
        if not self.split_path.is_file():
            raise ValueError(f"{self.split_path} not found; run: ragkit bench prepare {self.name}")
        frozen = load_split(self.split_path)
        questions, relevant = self._evaluated()
        part = {**dict.fromkeys(frozen.dev, "dev"), **dict.fromkeys(frozen.test, "test")}
        if part.keys() != relevant.keys():
            raise ValueError(f"{self.split_path} does not list the same queries as the data")
        for query in sorted(part):
            if split not in ("all", part[query]):
                continue
            yield EvalItem.model_validate(
                {
                    "id": query,
                    "benchmark": self.name,
                    "question": questions[query],
                    "evidence": [
                        EvidenceSpan(doc, relevance=score) for doc, score in relevant[query].items()
                    ],
                    "split": part[query],
                }
            )

    def score(self, item: EvalItem, answer: Answer) -> dict[str, float]:
        """BEIR is retrieval only: it has no official answer scorer (see ``eval.metrics``)."""
        return {}


def _known(name: str) -> BeirDataset:
    if name not in DATASETS:
        raise ValueError(f"unknown benchmark {name!r}; available: {', '.join(sorted(DATASETS))}")
    return DATASETS[name]


def adapter_for(name: str, data_root: Path, splits_dir: Path) -> BeirAdapter:
    """The adapter of a prepared BEIR dataset."""
    _known(name)
    return BeirAdapter(name, data_root / name, splits_dir)


@dataclass(frozen=True)
class PrepareReport:
    name: str
    source: dict[str, str]
    downloaded: bool
    documents: int
    empty_documents: int
    queries: int
    queries_without_relevant: int
    judged_documents_missing: int  # judged relevant but not in the corpus
    dev: int
    test: int
    split_path: Path
    split_created: bool


def prepare(
    name: str,
    data_root: Path = DATA_ROOT,
    splits_dir: Path = Path("eval/splits"),
    *,
    fetch: Fetch | None = None,
) -> PrepareReport:
    """Download and convert a dataset, check it, and freeze (or verify) its dev/test split."""
    dataset = _known(name)
    directory = data_root / name
    downloaded = download(dataset, directory, fetch=fetch)
    adapter = BeirAdapter(name, directory, splits_dir)
    document_ids: set[str] = set()
    empty = 0
    for document in adapter.documents():
        document_ids.add(document.doc_id)
        empty += not document.text
    judged = adapter.judgments()
    ids = adapter.query_ids()
    relevant_documents = {
        d for scores in judged.values() for d, score in scores.items() if score > 0
    }
    split, created = freeze_split(adapter.split_path, name, ids, source=dataset.source())
    return PrepareReport(
        name=name,
        source=dataset.source(),
        downloaded=downloaded,
        documents=len(document_ids),
        empty_documents=empty,
        queries=len(ids),
        queries_without_relevant=len(judged) - len(ids),
        judged_documents_missing=len(relevant_documents - document_ids),
        dev=len(split.dev),
        test=len(split.test),
        split_path=adapter.split_path,
        split_created=created,
    )
