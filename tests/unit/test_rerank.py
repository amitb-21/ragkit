"""The cross-encoder reranker (design 6.2, plan step 4.1), on a stub model: nothing is downloaded.

The one real-model test is marked slow.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import pytest

import ragkit.embed.sentence_transformers as st_module
from ragkit import registry
from ragkit.config import AppConfig
from ragkit.models import Chunk, ScoredChunk
from ragkit.ports import Reranker
from ragkit.retrieve.rerank import CrossEncoderReranker, build_reranker


def chunk(n: int, text: str | None = None, embed_text: str | None = None) -> ScoredChunk:
    body = text if text is not None else f"passage {n}"
    return ScoredChunk(Chunk(f"c{n}", f"d{n}", body, embed_text or body, 0, len(body)), 0.5, "rrf")


class StubCrossEncoder:
    """Looks like a CrossEncoder: a score per (question, passage) pair, from a table or the
    passage's number, and a record of every predict call."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}
        self.calls: list[list[tuple[str, str]]] = []
        self.threads: list[int] = []
        self.max_length = 512

    def predict(self, pairs: Sequence[tuple[str, str]], **kwargs: Any) -> list[float]:
        assert kwargs.get("show_progress_bar") is False
        self.calls.append(list(pairs))
        self.threads.append(threading.get_ident())
        return [self.scores.get(text, float(len(text))) for _, text in pairs]


def make(stub: StubCrossEncoder | None = None, **kw: Any) -> tuple[CrossEncoderReranker, Any]:
    stub = stub or StubCrossEncoder()
    seen: dict[str, Any] = {}

    def loader(**kwargs: Any) -> StubCrossEncoder:
        seen.update(kwargs)
        return stub

    return CrossEncoderReranker(loader=loader, **kw), (stub, seen)


async def test_candidates_come_back_best_first_with_their_chunks_unchanged() -> None:
    candidates = [chunk(1, "low"), chunk(2, "middle"), chunk(3, "high")]
    stub = StubCrossEncoder({"low": 0.1, "middle": 0.5, "high": 0.9})
    reranker, _ = make(stub)
    out = await reranker.rerank("q", candidates, top_n=3)
    assert [r.chunk.chunk_id for r in out] == ["c3", "c2", "c1"]
    assert [r.score for r in out] == [0.9, 0.5, 0.1]  # the model's scores replace the old ones
    assert {r.source for r in out} == {"rerank"}
    by_id = {c.chunk.chunk_id: c.chunk for c in candidates}
    assert all(r.chunk is by_id[r.chunk.chunk_id] for r in out)  # same chunk objects: identity kept


async def test_only_top_n_are_returned_and_asking_for_more_than_there_are_is_fine() -> None:
    candidates = [chunk(n, "x" * n) for n in range(1, 8)]
    reranker, _ = make()
    out = await reranker.rerank("q", candidates, top_n=3)
    assert [r.chunk.chunk_id for r in out] == ["c7", "c6", "c5"]
    assert len(await reranker.rerank("q", candidates, top_n=50)) == 7
    with pytest.raises(ValueError, match="top_n"):
        await reranker.rerank("q", candidates, top_n=0)


async def test_candidates_are_scored_in_batches_of_batch_size_in_their_own_order() -> None:
    candidates = [chunk(n, f"text {n}") for n in range(7)]
    reranker, (stub, _) = make(batch_size=3)
    await reranker.rerank("the question", candidates, top_n=7)
    assert [len(call) for call in stub.calls] == [3, 3, 1]
    flat = [pair for call in stub.calls for pair in call]
    assert flat == [("the question", f"text {n}") for n in range(7)]


async def test_equal_scores_keep_the_order_the_candidates_came_in() -> None:
    candidates = [chunk(n, "same") for n in range(5)]
    reranker, _ = make()
    out = await reranker.rerank("q", candidates, top_n=5)
    assert [r.chunk.chunk_id for r in out] == [f"c{n}" for n in range(5)]


async def test_no_candidates_means_no_model_call() -> None:
    reranker, (stub, _) = make()
    assert await reranker.rerank("q", [], top_n=5) == []
    assert stub.calls == []


async def test_the_model_reads_the_text_the_embedder_read_and_runs_off_the_event_loop() -> None:
    candidates = [chunk(1, "body", embed_text="Title > Heading\nbody")]
    reranker, (stub, _) = make()
    await reranker.rerank("q", candidates, top_n=1)
    assert stub.calls == [[("q", "Title > Heading\nbody")]]
    assert stub.threads and stub.threads[0] != threading.get_ident()


async def test_a_blank_embed_text_falls_back_to_the_passage_text() -> None:
    bare = ScoredChunk(Chunk("c1", "d1", "body", "", 0, 4), 0.5, "rrf")
    reranker, (stub, _) = make()
    await reranker.rerank("q", [bare], top_n=1)
    assert stub.calls == [[("q", "body")]]


def test_settings_reach_the_loader_and_are_checked() -> None:
    reranker, (_, seen) = make(model="some/model", max_length=256, device="cpu", revision="abc")
    assert seen == {"model": "some/model", "device": "cpu", "max_length": 256, "revision": "abc"}
    assert reranker.model_id == "some/model"
    assert isinstance(reranker, Reranker)
    with pytest.raises(ValueError, match="batch_size"):
        make(batch_size=0)
    with pytest.raises(ValueError, match="max_length"):
        make(max_length=0)


def test_device_auto_uses_the_gpu_where_there_is_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(st_module, "_cuda_available", lambda: True)
    assert make()[1][1]["device"] == "cuda"
    monkeypatch.setattr(st_module, "_cuda_available", lambda: False)
    assert make()[1][1]["device"] == "cpu"


def test_the_cross_encoder_is_registered_and_built_from_the_config_section() -> None:
    assert "cross-encoder" in registry.available("reranker")
    assert "fake" in registry.available("reranker")
    config = AppConfig(reranker={"type": "fake"})
    assert build_reranker(config.reranker) is not None  # settings the adapter lacks are left out
    assert build_reranker(AppConfig().reranker) is None  # type none: no reranker
    with pytest.raises(ValueError, match="unknown reranker"):
        build_reranker(AppConfig(reranker={"type": "nonsense"}).reranker)


async def test_the_fake_reranker_prefers_passages_that_share_words_with_the_question() -> None:
    reranker = build_reranker(AppConfig(reranker={"type": "fake"}).reranker)
    assert reranker is not None
    candidates = [chunk(1, "unrelated words"), chunk(2, "annual leave days per year")]
    out = await reranker.rerank("how many annual leave days", candidates, top_n=2)
    assert [r.chunk.chunk_id for r in out] == ["c2", "c1"]


def test_reranker_settings_are_part_of_the_config_hash() -> None:
    a = AppConfig(reranker={"type": "cross-encoder"})
    b = AppConfig(reranker={"type": "cross-encoder", "batch_size": 8})
    assert a.config_hash() != b.config_hash() != AppConfig().config_hash()


@pytest.mark.slow
async def test_the_real_model_puts_the_answering_passage_first() -> None:
    reranker = CrossEncoderReranker()
    candidates = [
        chunk(1, "The office is closed on public holidays."),
        chunk(2, "Sick leave is 12 days per year."),
        chunk(3, "Expenses are reimbursed within 30 days."),
    ]
    out = await reranker.rerank("How many sick leave days are there?", candidates, top_n=3)
    assert out[0].chunk.chunk_id == "c2"


def test_half_precision_is_passed_to_the_loader_only_when_asked_and_only_on_a_gpu() -> None:
    _, (_, plain) = make(device="cpu")
    assert "dtype" not in plain  # the loader's own default, as before
    _, (_, half) = make(device="cuda", dtype="float16")
    assert half["dtype"] == "float16"
    with pytest.raises(ValueError, match=r"float16.*GPU"):
        make(device="cpu", dtype="float16")
    with pytest.raises(ValueError, match="dtype"):
        make(device="cuda", dtype="float8")


def test_the_config_section_carries_the_dtype_to_the_adapter() -> None:
    config = AppConfig(reranker={"type": "fake", "dtype": "float16"})
    assert config.reranker.dtype == "float16"
    assert AppConfig().reranker.dtype is None
