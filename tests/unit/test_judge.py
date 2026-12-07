"""The LLM judge (plan step 4.4, design 13.3): correctness 0-2 against the reference answer and,
for answers with sources, whether each sentence is supported. No real model is called."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from eval.judge import JudgeError, LLMJudge, build_judge, judge_llm_settings
from ragkit.config import AppConfig
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Answer, Chunk


@dataclass
class Item:
    question: str = "Which company made the deal?"
    answer: str = "Google"
    answerable: bool = True


def chunk(text: str, name: str = "a") -> Chunk:
    return Chunk(
        chunk_id=name,
        doc_id=f"doc-{name}",
        text=text,
        embed_text=text,
        heading_path=(),
        start=0,
        end=len(text),
        metadata={},
    )


SOURCES = (chunk("Google signed a default search deal.", "a"), chunk("It rained.", "b"))


def answered(text: str, context: tuple[Chunk, ...] = ()) -> Answer:
    return Answer("answered", text, context=context)


# --- correctness ----------------------------------------------------------------------------------


async def test_the_score_and_reason_are_read_from_the_reply() -> None:
    llm = FakeLLM(['{"score": 1, "reason": "Only half of it."}'])
    grades = await LLMJudge(llm).grade(Item(), answered("Alphabet, maybe."))
    assert (grades.correctness, grades.reason) == (1, "Only half of it.")
    assert grades.sentences == () and not grades.rule_graded
    system, user = (m.content for m in llm.calls[0])
    assert "Score 2" in system and "Score 0" in system
    assert "Which company made the deal?" in user
    assert "Google" in user and "Alphabet, maybe." in user


async def test_the_candidate_answer_is_given_without_its_citation_markers() -> None:
    llm = FakeLLM(['{"score": 2, "reason": "Same."}'])
    await LLMJudge(llm).grade(Item(), answered("Google [1][2]."))
    assert "[1]" not in llm.calls[0][1].content


async def test_an_unanswerable_question_is_said_to_be_one() -> None:
    llm = FakeLLM(['{"score": 0, "reason": "It answered."}'])
    item = Item(answer="Insufficient information.", answerable=False)
    await LLMJudge(llm).grade(item, answered("Apple."))
    assert "cannot be answered" in llm.calls[0][1].content


@pytest.mark.parametrize(("answerable", "score"), [(True, 0), (False, 2)])
async def test_an_abstention_is_scored_by_rule_without_a_call(answerable: bool, score: int) -> None:
    llm = FakeLLM([])
    grades = await LLMJudge(llm).grade(
        Item(answerable=answerable), Answer("not_found", "I could not find it.")
    )
    assert grades.correctness == score and grades.rule_graded
    assert llm.calls == []


@pytest.mark.parametrize(
    "reply", ["I think it is fine", '{"score": 3}', '{"score": "good"}', '{"reason": "x"}', "[]"]
)
async def test_a_reply_without_a_score_of_0_1_or_2_is_an_error_not_a_grade(reply: str) -> None:
    with pytest.raises(JudgeError):
        await LLMJudge(FakeLLM([reply])).grade(Item(), answered("Google."))


async def test_a_reply_wrapped_in_other_text_is_still_read() -> None:
    llm = FakeLLM(['Here:\n```json\n{"score": 2, "reason": "Same fact."}\n```'])
    assert (await LLMJudge(llm).grade(Item(), answered("Google."))).correctness == 2


# --- faithfulness ---------------------------------------------------------------------------------


async def test_each_sentence_is_graded_against_the_sources_with_the_question_given() -> None:
    llm = FakeLLM(['{"score": 2, "reason": "ok"}', '{"verdicts": [true, false]}'])
    grades = await LLMJudge(llm).grade(
        Item(), answered("Google [1]. Apple paid for it [1].", SOURCES)
    )
    assert [(s, n, ok) for s, n, ok in grades.sentences] == [
        ("Google [1].", (1,), True),
        ("Apple paid for it [1].", (1,), False),
    ]
    system, user = (m.content for m in llm.calls[1])
    assert "answer to the question" in system  # a bare name is read as that
    assert "Which company made the deal?" in user and "default search deal" in user
    assert "It rained." not in user  # only what was cited
    assert "exactly 2 verdicts" in user


async def test_a_sentence_without_a_citation_is_graded_against_every_source() -> None:
    llm = FakeLLM(['{"score": 2, "reason": "ok"}', '{"verdicts": [true]}'])
    await LLMJudge(llm).grade(Item(), answered("Google made it.", SOURCES))
    user = llm.calls[1][1].content
    assert "default search deal" in user and "It rained." in user


async def test_unreadable_faithfulness_verdicts_are_an_error() -> None:
    llm = FakeLLM(['{"score": 2, "reason": "ok"}', '{"verdicts": [true, true]}'])
    with pytest.raises(JudgeError):
        await LLMJudge(llm).grade(Item(), answered("Google [1].", SOURCES))


async def test_both_calls_tokens_are_counted() -> None:
    llm = FakeLLM(['{"score": 2, "reason": "ok"}', '{"verdicts": [true]}'])
    grades = await LLMJudge(llm).grade(Item(), answered("Google [1].", SOURCES))
    one = await LLMJudge(FakeLLM(['{"score": 2, "reason": "ok"}'])).grade(
        Item(), answered("Google [1].")
    )
    assert grades.usage["input_tokens"] > one.usage["input_tokens"] > 0


# --- configuration --------------------------------------------------------------------------------


def test_the_judge_and_its_prompt_versions_come_from_the_configuration() -> None:
    config = AppConfig(eval={"judge": {"llm": {"model": "referee", "use_api_key": False}}})
    judge = build_judge(config)
    assert judge.model_id == "referee"
    assert config.eval.judge.correctness_prompt == "judge_correctness_v1"
    assert config.eval.judge.faithfulness_prompt == "judge_faithfulness_v1"
    with pytest.raises(ValueError, match="unknown judge prompt"):
        LLMJudge(FakeLLM([]), correctness_prompt="judge_correctness_v9")
    with pytest.raises(ValueError, match="unknown judge type"):
        build_judge(AppConfig(eval={"judge": {"type": "vibes"}}))


def test_a_judge_on_the_answer_models_server_uses_its_key_and_no_other_server_does() -> None:
    same = AppConfig(
        llm={"base_url": "https://api.example/v1", "api_key": "sk-answer"},
        eval={"judge": {"llm": {"base_url": "https://api.example/v1", "model": "m"}}},
    )
    key = judge_llm_settings(same).api_key
    assert key is not None and key.get_secret_value() == "sk-answer"
    other = AppConfig(
        llm={"base_url": "https://api.example/v1", "api_key": "sk-answer"},
        eval={"judge": {"llm": {"base_url": "http://localhost:11434/v1", "model": "m"}}},
    )
    assert judge_llm_settings(other).api_key is None


async def test_a_failed_grade_still_says_what_its_calls_used() -> None:
    llm = FakeLLM(['{"score": 2, "reason": "ok"}', "no verdicts here"])
    with pytest.raises(JudgeError) as failure:
        await LLMJudge(llm).grade(Item(), answered("Google [1].", SOURCES))
    one = await LLMJudge(FakeLLM(['{"score": 2}'])).grade(Item(), answered("Google [1]."))
    assert failure.value.usage["input_tokens"] > one.usage["input_tokens"]
