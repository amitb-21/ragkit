"""The BEIR adapter, the downloader's conversion and the frozen dev/test splits (design 15)."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from eval.benchmarks.base import BenchmarkAdapter, freeze_split, load_split, make_split
from eval.benchmarks.beir import DATASETS, BeirAdapter, download, prepare
from eval.schema import EvidenceSpan
from ragkit.cli import app
from ragkit.models import Answer

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tiny(fixtures_dir: Path) -> Path:
    return fixtures_dir / "beir" / "tiny"


# --- the split --------------------------------------------------------------------------------

IDS = [str(i) for i in range(300)]


def test_the_split_is_deterministic_disjoint_and_complete() -> None:
    dev, test = make_split(IDS)
    assert (len(dev), len(test)) == (90, 210)
    assert not set(dev) & set(test)
    assert sorted([*dev, *test]) == sorted(IDS)
    assert dev == sorted(dev) and test == sorted(test)
    assert make_split(list(reversed(IDS))) == (dev, test)  # input order does not matter
    assert make_split(IDS, seed=1) != (dev, test)


def test_the_split_follows_the_hash_of_seed_and_id() -> None:
    """Written out, so a committed split can be reproduced with nothing but SHA-256."""
    ids = [f"q{i}" for i in range(10)]
    by_hash = sorted(ids, key=lambda i: hashlib.sha256(f"0:{i}".encode()).hexdigest())
    assert make_split(ids)[0] == sorted(by_hash[:3])


@pytest.mark.parametrize(("n", "n_dev"), [(323, 97), (648, 194), (10, 3), (2, 1)])
def test_dev_is_thirty_percent_rounded(n: int, n_dev: int) -> None:
    assert len(make_split([str(i) for i in range(n)])[0]) == n_dev


def test_a_split_file_is_created_once_and_then_only_read(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    first, created = freeze_split(path, "x", IDS, source={"revision": "abc"})
    assert created
    written = path.read_bytes()
    assert b"\r" not in written
    again, created = freeze_split(path, "x", IDS, source={"revision": "abc"})
    assert (again, created) == (first, False)
    assert path.read_bytes() == written
    assert load_split(path) == first


@pytest.mark.parametrize(
    ("ids", "source", "match"),
    [
        (IDS[:-1], {"revision": "abc"}, "queries"),
        ([*IDS, "new"], {"revision": "abc"}, "queries"),
        (IDS, {"revision": "other"}, "revision"),
    ],
)
def test_a_frozen_split_is_never_regenerated_silently(
    tmp_path: Path, ids: Sequence[str], source: dict[str, str], match: str
) -> None:
    path = tmp_path / "x.json"
    freeze_split(path, "x", IDS, source={"revision": "abc"})
    written = path.read_bytes()
    with pytest.raises(ValueError, match=match):
        freeze_split(path, "x", ids, source=source)
    assert path.read_bytes() == written


def test_a_split_file_with_an_id_in_both_parts_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    freeze_split(path, "x", IDS, source={})
    data = json.loads(path.read_text(encoding="utf-8"))
    data["test"].append(data["dev"][0])
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="both"):
        load_split(path)


# --- the adapter ------------------------------------------------------------------------------


def adapter(tiny: Path, tmp_path: Path) -> BeirAdapter:
    made = BeirAdapter("beir-tiny", tiny, tmp_path / "splits")
    freeze_split(made.split_path, "beir-tiny", made.query_ids(), source={})
    return made


def test_documents_become_standard_documents(tiny: Path, tmp_path: Path) -> None:
    docs = {d.doc_id: d for d in adapter(tiny, tmp_path).documents()}
    assert list(docs) == ["d1", "d2", "d3", "d4", "d5"]
    assert docs["d1"].title == "Sick leave"
    assert docs["d1"].text == "A medical certificate is needed after two days."
    assert docs["d2"].text == "Remote work needs   written approval.\n\nEquipment is returned."
    assert docs["d3"].title == ""
    assert docs["d4"].text == "Only a title"  # a title alone must still be retrievable
    assert docs["d5"].text == ""
    assert docs["d1"].metadata["benchmark"] == "beir-tiny"
    assert docs["d1"].content_hash


def test_queries_and_judgments_become_evaluation_items(tiny: Path, tmp_path: Path) -> None:
    made = adapter(tiny, tmp_path)
    assert made.query_ids() == ["q1", "q2", "q5"]  # q3 has nothing relevant, q4 no test judgment
    items = {item.id: item for item in made.items("all")}
    assert sorted(items) == ["q1", "q2", "q5"]
    first = items["q1"]
    assert first.question == "When is a medical certificate needed?"
    assert first.benchmark == "beir-tiny"
    assert first.answerable and first.answer == "" and first.tags == ()
    assert first.evidence == (EvidenceSpan("d1", relevance=2), EvidenceSpan("d4"))
    assert EvidenceSpan("gone") in items["q5"].evidence  # kept: it counts against recall


def test_items_follow_the_frozen_split(tiny: Path, tmp_path: Path) -> None:
    made = adapter(tiny, tmp_path)
    split = load_split(made.split_path)
    dev = list(made.items("dev"))
    test = list(made.items("test"))
    assert [i.id for i in dev] == list(split.dev)
    assert [i.id for i in test] == list(split.test)
    assert {i.split for i in dev} == {"dev"}
    assert {i.split for i in test} == {"test"}
    assert {i.id: i.split for i in made.items("all")} == {
        **dict.fromkeys(split.dev, "dev"),
        **dict.fromkeys(split.test, "test"),
    }
    with pytest.raises(ValueError, match="split"):
        list(made.items("train"))


def test_the_adapter_satisfies_the_protocol_and_has_no_official_answer_scorer(
    tiny: Path, tmp_path: Path
) -> None:
    made = adapter(tiny, tmp_path)
    assert isinstance(made, BenchmarkAdapter)
    assert made.score(next(iter(made.items("all"))), Answer("not_found")) == {}


def test_missing_files_and_a_missing_split_say_what_to_run(tiny: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"ragkit bench prepare"):
        list(BeirAdapter("beir-tiny", tmp_path / "nowhere", tmp_path).documents())
    with pytest.raises(ValueError, match=r"ragkit bench prepare"):
        list(BeirAdapter("beir-tiny", tiny, tmp_path / "no-splits").items("dev"))


@pytest.mark.parametrize(
    ("name", "content", "match"),
    [
        ("corpus.jsonl", '{"_id": "d1", "text": "a"}\n{"_id": "d1", "text": "b"}\n', "twice"),
        ("corpus.jsonl", "not json\n", r"corpus\.jsonl.*line 1"),
        ("qrels.tsv", "wrong\theader\n", "header"),
        ("qrels.tsv", "query-id\tcorpus-id\tscore\nunknown\td1\t1\n", "unknown"),
    ],
)
def test_broken_data_is_reported(
    tiny: Path, tmp_path: Path, name: str, content: str, match: str
) -> None:
    broken = tmp_path / "broken"
    shutil.copytree(tiny, broken)
    (broken / name).write_text(content, encoding="utf-8")
    made = BeirAdapter("beir-tiny", broken, tmp_path)
    with pytest.raises(ValueError, match=match):
        list(made.documents())
        made.query_ids()


# --- download and prepare ---------------------------------------------------------------------


class FakeHub:
    """Serves the tiny fixture the way Hugging Face serves BEIR: parquet files and a TSV."""

    def __init__(self, tiny: Path, scratch: Path) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.files: dict[str, Path] = {"test.tsv": tiny / "qrels.tsv"}
        scratch.mkdir()
        for kind in ("corpus", "queries"):
            lines = (tiny / f"{kind}.jsonl").read_text(encoding="utf-8").splitlines()
            rows = [{"title": "", **json.loads(line)} for line in lines]
            target = scratch / f"{kind}.parquet"
            pq.write_table(pa.Table.from_pylist(rows), target)
            self.files[f"{kind}/{kind}-00000-of-00001.parquet"] = target

    def __call__(self, repo: str, filename: str, revision: str, directory: Path) -> Path:
        self.calls.append((repo, filename, revision))
        return self.files[filename]


def test_the_three_datasets_are_pinned_to_a_commit() -> None:
    assert sorted(DATASETS) == ["beir-fiqa", "beir-nfcorpus", "beir-scifact"]
    for name, dataset in DATASETS.items():
        assert dataset.repo == f"BeIR/{name.removeprefix('beir-')}"
        assert dataset.qrels_repo == f"{dataset.repo}-qrels"
        for revision in (dataset.revision, dataset.qrels_revision):
            assert len(revision) == 40 and int(revision, 16) >= 0


def test_download_converts_once_to_the_beir_layout(tiny: Path, tmp_path: Path) -> None:
    hub = FakeHub(tiny, tmp_path / "hub")
    dataset = DATASETS["beir-scifact"]
    directory = tmp_path / "data"
    assert download(dataset, directory, fetch=hub) is True
    assert hub.calls == [
        ("BeIR/scifact", "corpus/corpus-00000-of-00001.parquet", dataset.revision),
        ("BeIR/scifact", "queries/queries-00000-of-00001.parquet", dataset.revision),
        ("BeIR/scifact-qrels", "test.tsv", dataset.qrels_revision),
    ]
    converted = BeirAdapter("beir-scifact", directory, tmp_path)
    original = BeirAdapter("beir-scifact", tiny, tmp_path)
    assert list(converted.documents()) == list(original.documents())
    assert converted.query_ids() == original.query_ids()
    assert download(dataset, directory, fetch=hub) is False
    assert len(hub.calls) == 3


def test_an_interrupted_download_is_done_again(tiny: Path, tmp_path: Path) -> None:
    hub = FakeHub(tiny, tmp_path / "hub")
    dataset = DATASETS["beir-scifact"]
    del hub.files["test.tsv"]
    with pytest.raises(KeyError):
        download(dataset, tmp_path / "data", fetch=hub)
    hub.files["test.tsv"] = tiny / "qrels.tsv"
    assert download(dataset, tmp_path / "data", fetch=hub) is True


def test_prepare_counts_and_freezes_the_split(tiny: Path, tmp_path: Path) -> None:
    hub = FakeHub(tiny, tmp_path / "hub")
    report = prepare("beir-scifact", tmp_path / "data", tmp_path / "splits", fetch=hub)
    assert (report.documents, report.empty_documents) == (5, 1)
    assert (report.queries, report.dev, report.test) == (3, 1, 2)
    assert report.queries_without_relevant == 1
    assert report.judged_documents_missing == 1
    assert report.split_created
    split = load_split(report.split_path)
    assert split.benchmark == "beir-scifact"
    assert split.source["revision"] == DATASETS["beir-scifact"].revision
    assert not prepare(
        "beir-scifact", tmp_path / "data", tmp_path / "splits", fetch=hub
    ).split_created


def test_an_unknown_benchmark_lists_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"unknown benchmark.*beir-fiqa.*beir-scifact"):
        prepare("beir-nope", tmp_path, tmp_path)


def test_cli_prepare_prints_counts_and_split_sizes(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("eval.benchmarks.beir.hf_fetch", FakeHub(tiny, tmp_path / "hub"))
    config = tmp_path / "cfg.yaml"
    config.write_text(
        f"eval: {{ splits_dir: '{(tmp_path / 'splits').as_posix()}' }}\n", encoding="utf-8"
    )
    args = ["bench", "prepare", "beir-scifact", "--config", str(config)]
    result = CliRunner().invoke(app, [*args, "--data-dir", str(tmp_path / "data")])
    assert result.exit_code == 0, result.output
    assert "documents: 5" in result.output
    assert "queries: 3" in result.output
    assert "dev: 1" in result.output and "test: 2" in result.output
    assert (tmp_path / "splits" / "beir-scifact.json").is_file()
    result = CliRunner().invoke(app, ["bench", "prepare", "beir-nope", "--config", str(config)])
    assert result.exit_code == 1
    assert "unknown benchmark" in result.output


# --- the committed splits ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "queries", "n_dev"),
    [("beir-scifact", 300, 90), ("beir-nfcorpus", 323, 97), ("beir-fiqa", 648, 194)],
)
def test_the_committed_split_is_what_the_rule_produces(name: str, queries: int, n_dev: int) -> None:
    split = load_split(ROOT / "eval" / "splits" / f"{name}.json")
    assert split.benchmark == name
    assert (split.seed, split.dev_fraction) == (0, 0.3)
    assert split.source["revision"] == DATASETS[name].revision
    assert split.source["qrels_revision"] == DATASETS[name].qrels_revision
    assert (len(split.dev), len(split.test)) == (n_dev, queries - n_dev)
    assert make_split([*split.dev, *split.test]) == (list(split.dev), list(split.test))
