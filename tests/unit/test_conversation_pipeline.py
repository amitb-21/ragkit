"""Follow-up questions inside a session (design 11.7), with fakes."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from ragkit.conversation.condense import LLMCondenser
from ragkit.conversation.sessions import SessionAccessError, SQLiteSessionStore
from ragkit.generate.context import PromptBuilder
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Chunk, Query, ScoredChunk, Turn
from ragkit.pipeline import PipelineConfig, RAGPipeline
from ragkit.tokenize import WordTokenizer


def chunk(n: int, text: str) -> Chunk:
    return Chunk(f"c{n}", f"doc{n}.md", text, text, 0, len(text), ("Leave",))


class Retriever:
    """Returns chunk 1 for questions about contractors and chunk 2 for the rest."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    async def retrieve(self, query: Query, k: int) -> list[ScoredChunk]:
        self.questions.append(query.text)
        await asyncio.sleep(0)
        n = 1 if "contract" in query.text.lower() else 2
        return [ScoredChunk(chunk(n, f"policy text {n}"), 1.0, "rrf")]


def build(
    tmp_path: Path, answers: Sequence[str], when: str = "always"
) -> tuple[RAGPipeline, FakeLLM, Retriever, SQLiteSessionStore]:
    llm, retriever = FakeLLM(answers), Retriever()
    store = SQLiteSessionStore(tmp_path / "s.sqlite", ttl_s=600)
    pipeline = RAGPipeline(
        retriever,
        PromptBuilder(
            WordTokenizer(), version="answer_v1", context_chunks=5, context_max_tokens=500
        ),
        llm,
        PipelineConfig(),
        sessions=store,
        condenser=LLMCondenser(llm, when=when),  # type: ignore[arg-type]
        history_turns=3,
        answer_turns=2,
    )
    return pipeline, llm, retriever, store


async def test_three_turns_each_follow_up_is_retrieved_with_its_standalone_question(
    tmp_path: Path,
) -> None:
    pipeline, llm, retriever, store = build(
        tmp_path,
        [
            "Contract staff get 5 days [1].",  # turn 1: the answer (no condensing call)
            "Do interns get sick leave?",  # turn 2: the rewrite
            "Interns get 3 days [1].",  # turn 2: the answer
            "Is sick leave for interns paid?",  # turn 3: the rewrite
            "Yes, it is paid [1].",  # turn 3: the answer
        ],
    )
    q = lambda text: Query(text, "docs")  # noqa: E731
    first = await pipeline.answer(
        q("Can contract staff take sick leave?"), session_id="s", user_id="u"
    )
    assert first.standalone_question == "" and len(llm.calls) == 1  # a first turn is not condensed
    second = await pipeline.answer(q("What about interns?"), session_id="s", user_id="u")
    assert second.standalone_question == "Do interns get sick leave?"
    third = await pipeline.answer(q("Is that paid?"), session_id="s", user_id="u")
    assert third.standalone_question == "Is sick leave for interns paid?"
    assert retriever.questions == [
        "Can contract staff take sick leave?",
        "Do interns get sick leave?",
        "Is sick leave for interns paid?",
    ]
    # the condenser of turn 3 was given the two earlier turns
    rewrite_prompt = "\n".join(m.content for m in llm.calls[3])
    assert "What about interns?" in rewrite_prompt and "Interns get 3 days" in rewrite_prompt
    assert [t.question for t in await store.history("s", "u", 10)] == [
        "Can contract staff take sick leave?",
        "What about interns?",
        "Is that paid?",
    ]


async def test_the_answer_prompt_has_the_last_turns_but_cites_only_this_turns_sources(
    tmp_path: Path,
) -> None:
    pipeline, llm, _, _ = build(
        tmp_path,
        ["Contract staff get 5 days [1].", "Do interns get leave?", "Interns get 3 days [1]."],
    )
    await pipeline.answer(
        Query("Can contract staff take sick leave?", "docs"), session_id="s", user_id="u"
    )
    answer = await pipeline.answer(
        Query("What about interns?", "docs"), session_id="s", user_id="u"
    )
    final = "\n".join(m.content for m in llm.calls[-1])
    assert "Can contract staff take sick leave?" in final and "Contract staff get 5 days" in final
    assert "not a source" in final.lower()
    assert [c.chunk_id for c in answer.citations] == ["c2"]  # this turn's chunk, not turn 1's c1
    assert answer.citations[0].n == 1


async def test_a_first_question_in_a_new_session_costs_no_condensing_call(tmp_path: Path) -> None:
    pipeline, llm, _, _ = build(tmp_path, ["Five days [1]."])
    await pipeline.answer(
        Query("Can contract staff take sick leave?", "docs"), session_id="new", user_id="u"
    )
    assert len(llm.calls) == 1


async def test_a_question_without_a_session_is_stateless(tmp_path: Path) -> None:
    pipeline, llm, retriever, store = build(tmp_path, ["Five days [1]."])
    answer = await pipeline.answer(Query("What about interns?", "docs"))
    assert answer.standalone_question == "" and len(llm.calls) == 1
    assert retriever.questions == ["What about interns?"]
    assert await store.history("s", "u", 5) == []


async def test_another_users_session_is_rejected_and_nothing_is_asked(tmp_path: Path) -> None:
    pipeline, llm, retriever, _ = build(tmp_path, ["Five days [1]."])
    await pipeline.answer(
        Query("Can contract staff take sick leave?", "docs"), session_id="s", user_id="ann"
    )
    calls = len(llm.calls)
    with pytest.raises(SessionAccessError):
        await pipeline.answer(Query("What about interns?", "docs"), session_id="s", user_id="bob")
    assert len(llm.calls) == calls and len(retriever.questions) == 1


async def test_a_not_found_turn_is_remembered_too(tmp_path: Path) -> None:
    pipeline, _, _, store = build(tmp_path, ["NOT_FOUND"])
    answer = await pipeline.answer(
        Query("Can contract staff take sick leave?", "docs"), session_id="s", user_id="u"
    )
    assert answer.status == "not_found"
    (turn,) = await store.history("s", "u", 5)
    assert turn.cited_chunk_ids == () and turn.question.startswith("Can contract")


async def test_the_cost_of_condensing_is_part_of_the_answers_usage(tmp_path: Path) -> None:
    pipeline, llm, _, _ = build(tmp_path, ["Five days [1].", "Do interns get leave?", "Three [1]."])
    await pipeline.answer(
        Query("Can contract staff take sick leave?", "docs"), session_id="s", user_id="u"
    )
    answer = await pipeline.answer(
        Query("What about interns?", "docs"), session_id="s", user_id="u"
    )
    assert answer.usage["condense_input_tokens"] > 0 and answer.usage["condense_output_tokens"] > 0
    assert "condense" in answer.timings_ms and "generate" in answer.timings_ms
    plain = sum(len(m.content.split()) for m in llm.calls[-1])
    assert answer.usage["input_tokens"] == plain  # input_tokens stays the answer call's own


async def test_history_can_be_given_directly_for_a_benchmark(tmp_path: Path) -> None:
    pipeline, llm, retriever, store = build(
        tmp_path, ["Do interns get sick leave?", "Three days [1]."]
    )
    history = [Turn("Can contract staff take sick leave?", "Five days [1].", ("c1",))]
    answer = await pipeline.answer(Query("What about interns?", "docs"), history=history)
    assert answer.standalone_question == "Do interns get sick leave?"
    assert retriever.questions == ["Do interns get sick leave?"]
    assert len(llm.calls) == 2 and await store.history("s", "u", 5) == []  # nothing stored
    with pytest.raises(ValueError, match="both"):
        await pipeline.answer(Query("x y", "docs"), history=history, session_id="s", user_id="u")


async def test_rewriting_can_be_switched_off_for_the_comparison(tmp_path: Path) -> None:
    pipeline, llm, retriever, _ = build(tmp_path, ["Three days [1]."])
    pipeline.condenser = None
    history = [Turn("Can contract staff take sick leave?", "Five days [1].", ("c1",))]
    answer = await pipeline.answer(Query("What about interns?", "docs"), history=history)
    assert answer.standalone_question == "" and retriever.questions == ["What about interns?"]
    assert len(llm.calls) == 1
    assert "Can contract staff take sick leave?" in "\n".join(m.content for m in llm.calls[0])
