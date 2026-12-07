"""The question-answering pipeline (design 6.4), with fakes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from ragkit.cli import app
from ragkit.config import AppConfig, load_config
from ragkit.generate.citations import cited_numbers
from ragkit.generate.context import PromptBuilder
from ragkit.generate.llm.base import MeteredCompletion
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Chunk, Completion, Query, ScoredChunk, Verification
from ragkit.obs.tracing import Tracer
from ragkit.pipeline import NOT_FOUND_ANSWER, PipelineConfig, RAGPipeline
from ragkit.tokenize import WordTokenizer

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "tests" / "fixtures" / "docs"
QUESTION = "When is the medical certificate due?"


def chunk(n: int, text: str = "A certificate is due within 3 days.") -> Chunk:
    header = "Handbook > Leave > Sick"
    return Chunk(
        chunk_id=f"c{n}",
        doc_id=f"doc{n}.md",
        text=text,
        embed_text=f"{header}\n\n{text}",
        start=10 * n,
        end=10 * n + 5,
        heading_path=("Leave", "Sick"),
    )


def ranked(*numbers: int) -> list[ScoredChunk]:
    return [ScoredChunk(chunk(n), 1.0 / (i + 1), "rrf") for i, n in enumerate(numbers)]


class FakeRetriever:
    def __init__(self, results: Sequence[ScoredChunk]) -> None:
        self.results = list(results)
        self.calls: list[tuple[Query, int]] = []

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        self.calls.append((query, k))
        await asyncio.sleep(0)
        return self.results[:k]


class ReversingReranker:
    def __init__(self) -> None:
        self.top_n = 0

    async def rerank(
        self, question: str, candidates: Sequence[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]:
        self.top_n = top_n
        return list(reversed(candidates))[:top_n]


class FakeVerifier:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[int, Chunk]]] = []

    async def verify(self, answer: str, cited: Mapping[int, Chunk]) -> Verification:
        self.calls.append((answer, dict(cited)))
        return Verification(((answer, (1,), True),))


def pipeline(
    results: Sequence[ScoredChunk],
    llm: FakeLLM,
    *,
    budget: int = 3000,
    **parts: Any,
) -> RAGPipeline:
    prompt = PromptBuilder(WordTokenizer(), context_chunks=3, context_max_tokens=budget)
    settings = PipelineConfig(candidates=7, context_chunks=3, max_answer_tokens=50)
    return RAGPipeline(FakeRetriever(results), prompt, llm, settings, **parts)


def ask(built: RAGPipeline, question: str = QUESTION) -> Any:
    return built.answer(Query(question, "demo"))


# --- answering --------------------------------------------------------------------------------


async def test_an_answer_comes_with_citations_of_the_sources_it_names() -> None:
    llm = FakeLLM(["Within 3 days [2]."])
    built = pipeline(ranked(1, 2, 3, 4), llm)
    answer = await ask(built)
    assert (answer.status, answer.text) == ("answered", "Within 3 days [2].")
    (citation,) = answer.citations
    assert (citation.n, citation.chunk_id, citation.doc_id) == (2, "c2", "doc2.md")
    assert (citation.title, citation.section) == ("Handbook", "Leave > Sick")
    assert (citation.start, citation.end, citation.supported) == (20, 25, None)
    assert answer.verification is None
    retriever = built.retriever
    assert isinstance(retriever, FakeRetriever)
    assert retriever.calls == [(Query(QUESTION, "demo"), 7)]
    (messages,) = llm.calls
    assert "[3] (Handbook > Leave > Sick)" in messages[1].content
    assert "[4]" not in messages[1].content  # context_chunks is 3
    assert messages[1].content.endswith(f"Question: {QUESTION}")
    assert answer.usage["input_tokens"] > 0 and answer.usage["output_tokens"] > 0
    assert "cost_usd" not in answer.usage  # unknown is not zero
    assert "invalid_citations" not in answer.usage


async def test_a_citation_of_a_source_that_was_not_given_is_counted_not_listed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The budget leaves room for one source only, so [2] points nowhere.
    answer = await ask(pipeline(ranked(1, 2), FakeLLM(["Yes [1][2][9]."]), budget=16))
    assert [c.n for c in answer.citations] == [1]
    assert answer.usage["invalid_citations"] == 2
    assert "[2, 9]" in caplog.text


async def test_the_cost_of_a_priced_call_is_reported() -> None:
    reply = MeteredCompletion("Yes [1].", 100, 5, "m", "stop", cost_usd=0.0001)
    answer = await ask(pipeline(ranked(1), FakeLLM([reply])))
    assert dict(answer.usage) == {"input_tokens": 100, "output_tokens": 5, "cost_usd": 0.0001}


async def test_a_reply_cut_off_at_the_token_limit_is_marked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reply = Completion("Within 3 [1] and", 10, 50, "m", "length")
    answer = await ask(pipeline(ranked(1), FakeLLM([reply])))
    assert answer.usage["truncated"] == 1
    assert "max_answer_tokens" in caplog.text


async def test_an_empty_reply_is_an_error_not_an_answer() -> None:
    reply = Completion("  ", 10, 0, "m", "length")
    with pytest.raises(ValueError, match=r"empty reply.*length"):
        await ask(pipeline(ranked(1), FakeLLM([reply])))


# --- abstaining -------------------------------------------------------------------------------


async def test_empty_retrieval_is_not_found_without_calling_the_llm() -> None:
    llm = FakeLLM(["never used"])
    answer = await ask(pipeline([], llm))
    assert (answer.status, answer.text) == ("not_found", NOT_FOUND_ANSWER)
    assert llm.calls == []
    assert (list(answer.citations), dict(answer.usage)) == ([], {})
    assert set(answer.timings_ms) == {"retrieve"}


async def test_the_models_not_found_reply_is_an_abstention_and_still_costs_tokens() -> None:
    verifier = FakeVerifier()
    answer = await ask(pipeline(ranked(1), FakeLLM(["NOT_FOUND"]), verifier=verifier))
    assert (answer.status, answer.text) == ("not_found", NOT_FOUND_ANSWER)
    assert list(answer.citations) == []
    assert answer.usage["input_tokens"] > 0
    assert verifier.calls == []


async def test_an_empty_question_is_refused() -> None:
    llm = FakeLLM(["never used"])
    with pytest.raises(ValueError, match="question"):
        await ask(pipeline(ranked(1), llm), "  ")
    assert llm.calls == []


# --- optional stages and timings --------------------------------------------------------------


async def test_a_reranker_chooses_the_context_and_a_verifier_sees_what_was_given() -> None:
    reranker, verifier = ReversingReranker(), FakeVerifier()
    llm = FakeLLM(["Yes [1]."])
    built = pipeline(ranked(1, 2, 3, 4), llm, reranker=reranker, verifier=verifier)
    answer = await ask(built)
    assert reranker.top_n == 3
    assert [c.chunk_id for c in answer.citations] == ["c4"]
    ((text, cited),) = verifier.calls
    assert text == "Yes [1]."
    assert {n: c.chunk_id for n, c in cited.items()} == {1: "c4", 2: "c3", 3: "c2"}
    assert answer.verification is not None


async def test_the_answer_lists_the_chunks_that_reached_the_prompt_in_order() -> None:
    answer = await ask(pipeline(ranked(1, 2, 3, 4), FakeLLM(["Yes [1]."])))
    assert [c.chunk_id for c in answer.context] == ["c1", "c2", "c3"]  # context_chunks is 3
    refused = await ask(pipeline(ranked(1, 2), FakeLLM(["NOT_FOUND"])))
    assert [c.chunk_id for c in refused.context] == ["c1", "c2"]  # shown, and not enough


async def test_a_per_document_cap_reranks_every_candidate_then_fills_the_context() -> None:
    # c1, c2 are two chunks of one article; the cap of one lets c3 and c4 in
    same = [ScoredChunk(replace(chunk(n), doc_id="doc.md"), 1.0, "rrf") for n in (1, 2)]
    results = same + ranked(3, 4)
    reranker = ReversingReranker()
    prompt = PromptBuilder(
        WordTokenizer(), context_chunks=3, context_max_tokens=3000, max_chunks_per_doc=1
    )
    settings = PipelineConfig(candidates=7, context_chunks=3, max_answer_tokens=50)
    built = RAGPipeline(FakeRetriever(results), prompt, FakeLLM(["Yes [1].", "Yes [1]."]), settings)
    plain = await ask(built)
    assert [c.chunk_id for c in plain.context] == ["c1", "c3", "c4"]
    built.reranker = reranker
    reranked = await ask(built)
    assert reranker.top_n == 4  # everything retrieved, so the cap has chunks to choose from
    assert [c.chunk_id for c in reranked.context] == ["c4", "c3", "c2"]


class Clock:
    """Advances one millisecond more at every reading: 1, 3, 6, 10, ... ms."""

    def __init__(self) -> None:
        self.now = 0.0
        self.step = 0

    def __call__(self) -> float:
        self.step += 1
        self.now += self.step / 1000
        return self.now


async def test_every_stage_is_timed_in_milliseconds() -> None:
    built = pipeline(
        ranked(1),
        FakeLLM(["Yes [1]."]),
        reranker=ReversingReranker(),
        verifier=FakeVerifier(),
        tracer=Tracer(clock=Clock()),
    )
    answer = await ask(built)
    assert list(answer.timings_ms) == ["retrieve", "rerank", "generate", "verify"]
    assert list(answer.timings_ms.values()) == pytest.approx([2, 4, 6, 8])


async def test_stages_that_did_not_run_have_no_timing() -> None:
    answer = await ask(pipeline(ranked(1), FakeLLM(["Yes [1]."])))
    assert list(answer.timings_ms) == ["retrieve", "generate"]
    assert all(ms >= 0 for ms in answer.timings_ms.values())


async def test_concurrent_questions_have_their_own_trace() -> None:
    built = pipeline(ranked(1), FakeLLM(default="Yes [1]."))
    first, second = await asyncio.gather(ask(built, "one?"), ask(built, "two?"))
    assert first.trace_id and second.trace_id and first.trace_id != second.trace_id
    assert list(first.timings_ms) == list(second.timings_ms) == ["retrieve", "generate"]


def test_a_stage_that_fails_is_still_timed() -> None:
    trace = Tracer(clock=Clock()).trace()
    with pytest.raises(RuntimeError), trace.span("retrieve"):
        raise RuntimeError("boom")
    with trace.span("retrieve"):
        pass
    assert trace.timings_ms() == {"retrieve": pytest.approx(6)}  # 2 + 4: same name adds up


# --- from configuration -----------------------------------------------------------------------


def write_config(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "chunker: { tokenizer: words, max_tokens: 80, min_tokens: 20 }\n"
        "embedder: { type: fake, model: fake, dim: 32, cache_path: null }\n"
        f"vector_store: {{ type: faiss, path: '{(tmp_path / 'indexes').as_posix()}' }}\n"
        "llm: { base_url: 'http://localhost:11434/v1', model: local, use_api_key: false }\n"
        + extra,
        encoding="utf-8",
    )
    return path


def ingest(config: Path) -> None:
    done = CliRunner().invoke(
        app, ["ingest", str(DOCS / "handbook.md"), "--collection", "demo", "--config", str(config)]
    )
    assert done.exit_code == 0, done.output


@pytest.mark.parametrize("sources", ["[bm25]", "[dense]", "[bm25, dense]"])
async def test_a_pipeline_built_from_config_answers_over_an_ingested_collection(
    tmp_path: Path, sources: str
) -> None:
    path = write_config(tmp_path, f"retrieval: {{ sources: {sources} }}\n")
    await asyncio.to_thread(ingest, path)
    llm = FakeLLM(default="Within 3 days [1].")
    built = RAGPipeline.from_config(load_config(path), llm=llm)
    try:
        answer = await built.answer(Query("medical certificate within 3 days", "demo"))
        again = await built.answer(Query("remote work approval", "demo"))
    finally:
        await built.aclose()
    assert answer.status == again.status == "answered"
    assert answer.citations[0].doc_id.endswith("handbook.md")
    assert answer.citations[0].title == "HR Handbook"
    assert "medical certificate" in llm.calls[0][1].content


async def test_a_collection_that_was_never_ingested_is_not_found(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    llm = FakeLLM(["never used"])
    built = RAGPipeline.from_config(load_config(write_config(tmp_path)), llm=llm)
    answer = await built.answer(Query("anything?", "nothing-here"))
    assert (answer.status, llm.calls) == ("not_found", [])
    assert "nothing-here@v1" in caplog.text


async def test_user_groups_are_refused_until_access_control_exists(tmp_path: Path) -> None:
    built = RAGPipeline.from_config(load_config(write_config(tmp_path)), llm=FakeLLM())
    with pytest.raises(ValueError, match="access control"):
        await built.answer(Query("q?", "demo", principal_groups=frozenset({"hr"})))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("reranker: { type: colbert }\n", "unknown reranker"),
        ("verifier: { type: vibes }\n", "unknown verifier"),
        ("retrieval: { query_transform: hyde }\n", "query_transform"),
    ],
)
def test_a_stage_that_is_not_built_yet_is_refused_not_skipped(
    tmp_path: Path, extra: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RAGPipeline.from_config(load_config(write_config(tmp_path, extra)), llm=FakeLLM())


def test_the_default_configuration_names_no_unbuilt_stage() -> None:
    for config in (AppConfig(), load_config(ROOT / "configs" / "base.yaml")):
        assert (config.reranker.type, config.verifier.type) == ("none", "none")


# --- the command ------------------------------------------------------------------------------


def reply(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "local",
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 9},
        },
    )


def run_ask(config: Path, question: str, collection: str = "demo") -> Any:
    return CliRunner().invoke(
        app, ["ask", question, "--collection", collection, "--config", str(config)]
    )


def test_ask_prints_the_answer_its_sources_timings_and_tokens(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    ingest(config)
    with respx.mock as router:
        router.post("http://localhost:11434/v1/chat/completions").mock(
            return_value=reply("Within 3 days of returning [1].")
        )
        done = run_ask(config, "medical certificate deadline")
    assert done.exit_code == 0, done.output
    assert "Within 3 days of returning [1]." in done.output
    assert "[1] HR Handbook > " in done.output and "handbook.md" in done.output
    assert "status: answered" in done.output
    assert "retrieve" in done.output and "generate" in done.output
    assert "input 200, output 9" in done.output
    assert "cost: unknown" in done.output  # no price configured for this model


def test_ask_says_when_nothing_was_retrieved(tmp_path: Path) -> None:
    done = run_ask(write_config(tmp_path), "anything?", collection="empty")
    assert done.exit_code == 0, done.output
    assert NOT_FOUND_ANSWER in done.output
    assert "has it been ingested" in done.output
    assert "no LLM call" in done.output


def test_ask_reports_an_llm_failure_as_an_error(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    ingest(config)
    with respx.mock as router:
        router.post("http://localhost:11434/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "no such model"}})
        )
        done = run_ask(config, "medical certificate deadline")
    assert done.exit_code == 1
    assert "error:" in done.output and "no such model" in done.output


# --- the abstention threshold (step 4.2) ------------------------------------------------------


class ScoringReranker:
    """Reranks by a given score per chunk id, best first."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    async def rerank(
        self, question: str, candidates: Sequence[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]:
        scored = [ScoredChunk(c.chunk, self.scores[c.chunk.chunk_id], "rerank") for c in candidates]
        return sorted(scored, key=lambda s: s.score, reverse=True)[:top_n]


def thresholded(
    threshold: float | None, scores: dict[str, float], llm: FakeLLM, **parts: Any
) -> RAGPipeline:
    prompt = PromptBuilder(WordTokenizer(), context_chunks=3, context_max_tokens=3000)
    settings = PipelineConfig(
        candidates=7, context_chunks=3, max_answer_tokens=50, abstain_threshold=threshold
    )
    return RAGPipeline(
        FakeRetriever(ranked(1, 2, 3)),
        prompt,
        llm,
        settings,
        reranker=ScoringReranker(scores),
        **parts,
    )


async def test_a_best_reranker_score_below_the_threshold_abstains_without_calling_the_llm() -> None:
    llm = FakeLLM(["never used"])
    answer = await ask(thresholded(0.5, {"c1": 0.2, "c2": 0.4, "c3": 0.1}, llm))
    assert (answer.status, answer.text) == ("not_found", NOT_FOUND_ANSWER)
    assert llm.calls == [] and answer.usage == {}
    assert answer.top_score == 0.4  # the best of the three, so the caller can see why
    assert list(answer.context) == []


async def test_a_score_at_or_above_the_threshold_goes_on_to_the_llm() -> None:
    llm = FakeLLM(["Yes [1]."])
    answer = await ask(thresholded(0.4, {"c1": 0.2, "c2": 0.4, "c3": 0.1}, llm))
    assert answer.status == "answered" and len(llm.calls) == 1
    assert answer.top_score == 0.4


async def test_without_a_threshold_every_score_goes_on_and_the_top_score_is_still_reported() -> (
    None
):
    llm = FakeLLM(["Yes [1]."])
    answer = await ask(thresholded(None, {"c1": -9.0, "c2": -8.0, "c3": -7.0}, llm))
    assert answer.status == "answered" and answer.top_score == -7.0


async def test_the_top_score_is_none_when_nothing_was_reranked() -> None:
    answer = await ask(pipeline(ranked(1), FakeLLM(["Yes [1]."])))
    assert answer.top_score is None


def test_a_threshold_without_a_reranker_is_refused_not_ignored(tmp_path: Path) -> None:
    config = load_config(write_config(tmp_path, "generation: { abstain_threshold: 0.3 }\n"))
    with pytest.raises(ValueError, match=r"abstain_threshold.*reranker"):
        RAGPipeline.from_config(config, llm=FakeLLM([]), sessions=False)


# --- citation verification policies (step 4.3) ------------------------------------------------


class ScriptedVerifier:
    """Verdicts per call, one list per answer; records what it was asked and charges tokens."""

    def __init__(self, *verdicts: list[bool]) -> None:
        self.verdicts = list(verdicts)
        self.answers: list[str] = []
        self.cited: list[dict[int, Chunk]] = []

    async def verify(self, answer: str, cited: Mapping[int, Chunk]) -> Verification:
        from ragkit.generate.verify import split_sentences

        self.answers.append(answer)
        self.cited.append(dict(cited))
        flags = self.verdicts.pop(0)
        sentences = split_sentences(answer)
        assert len(flags) == len(sentences), (flags, sentences)
        marked = tuple(
            (s, tuple(cited_numbers(s)), ok) for s, ok in zip(sentences, flags, strict=True)
        )
        return Verification(
            marked, usage={"input_tokens": 10.0, "output_tokens": 2.0, "cost_usd": 0.5}
        )


def verified(policy: str, verifier: ScriptedVerifier, llm: FakeLLM, **parts: Any) -> RAGPipeline:
    prompt = PromptBuilder(WordTokenizer(), context_chunks=3, context_max_tokens=3000)
    settings = PipelineConfig(
        candidates=7, context_chunks=3, max_answer_tokens=50, verify_policy=policy
    )
    return RAGPipeline(
        FakeRetriever(ranked(1, 2, 3)), prompt, llm, settings, verifier=verifier, **parts
    )


TWO = "Within 3 days [1]. Interns get ten [2]."


async def test_flag_keeps_the_answer_and_marks_sentences_and_citations() -> None:
    verifier = ScriptedVerifier([True, False])
    answer = await ask(verified("flag", verifier, FakeLLM([TWO])))
    assert answer.status == "answered" and answer.text == TWO
    assert [ok for _, _, ok in answer.verification.sentences] == [True, False]  # type: ignore[union-attr]
    assert {c.n: c.supported for c in answer.citations} == {1: True, 2: False}
    assert answer.verification.initial is None  # type: ignore[union-attr]  # nothing was changed
    assert [c.chunk_id for c in verifier.cited[0].values()] == ["c1", "c2", "c3"]  # all given


async def test_a_citation_is_supported_if_any_sentence_citing_it_is() -> None:
    verifier = ScriptedVerifier([True, False])
    answer = await ask(verified("flag", verifier, FakeLLM(["One [1]. Two [1]."])))
    assert {c.n: c.supported for c in answer.citations} == {1: True}


async def test_remove_drops_unsupported_sentences_and_keeps_what_the_check_said() -> None:
    verifier = ScriptedVerifier([True, False])
    answer = await ask(verified("remove", verifier, FakeLLM([TWO])))
    assert answer.status == "answered" and answer.text == "Within 3 days [1]."
    assert [c.n for c in answer.citations] == [1]  # [2] no longer appears
    assert [ok for _, _, ok in answer.verification.sentences] == [True]  # type: ignore[union-attr]
    assert [ok for _, _, ok in answer.verification.initial] == [True, False]  # type: ignore[union-attr]


async def test_when_nothing_is_supported_the_answer_is_not_found_whatever_the_policy() -> None:
    for policy in ("flag", "remove", "regenerate"):
        verifier = ScriptedVerifier([False, False], [False, False])
        llm = FakeLLM([TWO, TWO])
        answer = await ask(verified(policy, verifier, llm))
        assert (answer.status, answer.text) == ("not_found", NOT_FOUND_ANSWER), policy
        assert list(answer.citations) == []
        assert answer.verification is not None and answer.context  # what was said and shown
        assert answer.usage["input_tokens"] > 0


async def test_regenerate_asks_once_more_with_the_unsupported_sentences_named() -> None:
    verifier = ScriptedVerifier([True, False], [True])
    llm = FakeLLM([TWO, "Within 3 days [1]."])
    answer = await ask(verified("regenerate", verifier, llm))
    assert answer.status == "answered" and answer.text == "Within 3 days [1]."
    assert len(llm.calls) == 2
    feedback = " ".join(m.content for m in llm.calls[1])
    assert "Interns get ten [2]." in feedback and "not supported" in feedback.lower()
    assert "Within 3 days [1]." in feedback  # the first answer is in the conversation
    assert [ok for _, _, ok in answer.verification.initial] == [True, False]  # type: ignore[union-attr]
    assert [ok for _, _, ok in answer.verification.sentences] == [True]  # type: ignore[union-attr]


async def test_regenerate_does_not_ask_when_everything_is_supported() -> None:
    llm = FakeLLM([TWO])
    answer = await ask(verified("regenerate", ScriptedVerifier([True, True]), llm))
    assert answer.text == TWO and len(llm.calls) == 1
    assert answer.verification.initial is None  # type: ignore[union-attr]


async def test_regenerate_asks_only_once_and_flags_what_is_still_unsupported() -> None:
    verifier = ScriptedVerifier([False, True], [True, False])
    llm = FakeLLM([TWO, "Again [1]. Still wrong [2]."])
    answer = await ask(verified("regenerate", verifier, llm))
    assert len(llm.calls) == 2  # not a third time
    assert answer.text == "Again [1]. Still wrong [2]."
    assert [ok for _, _, ok in answer.verification.sentences] == [True, False]  # type: ignore[union-attr]


async def test_a_regenerated_reply_that_gives_up_is_not_found() -> None:
    llm = FakeLLM([TWO, "NOT_FOUND"])
    answer = await ask(verified("regenerate", ScriptedVerifier([True, False]), llm))
    assert (answer.status, answer.text) == ("not_found", NOT_FOUND_ANSWER)
    # what was wrong with the first answer is still on record
    assert answer.verification is not None and answer.verification.sentences == ()
    assert [ok for _, _, ok in answer.verification.initial or ()] == [True, False]


async def test_the_verifiers_and_the_second_answers_tokens_are_added_to_the_usage() -> None:
    llm = FakeLLM([TWO, "Within 3 days [1]."])
    answer = await ask(verified("regenerate", ScriptedVerifier([True, False], [True]), llm))
    assert (
        answer.usage["verify_input_tokens"] == 20.0 and answer.usage["verify_output_tokens"] == 4.0
    )
    assert answer.usage["verify_cost_usd"] == 1.0
    first = FakeLLM([TWO])
    single = await ask(verified("flag", ScriptedVerifier([True, True]), first))
    assert single.usage["verify_input_tokens"] == 10.0
    assert answer.usage["input_tokens"] > single.usage["input_tokens"]  # two answers' prompts


async def test_without_a_verifier_nothing_is_marked_and_the_policy_is_moot() -> None:
    answer = await ask(pipeline(ranked(1, 2), FakeLLM(["Yes [1]."])))
    assert answer.verification is None
    assert all(c.supported is None for c in answer.citations)


def test_a_policy_must_be_one_of_the_three() -> None:
    with pytest.raises(ValueError, match="verify_policy"):
        PipelineConfig(verify_policy="shred")
