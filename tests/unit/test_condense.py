"""Condensing a follow-up into a standalone question (design 11.7)."""

from __future__ import annotations

import pytest

from ragkit.conversation.condense import LLMCondenser, looks_standalone
from ragkit.generate.llm.base import MeteredCompletion
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Completion, Turn

HISTORY = [
    Turn("Can contract staff take sick leave?", "Yes, after 3 months [1].", ("c1",)),
    Turn("What about interns?", "Interns get 5 days [2].", ("c2",)),
]


def condenser(llm: FakeLLM, **kw: object) -> LLMCondenser:
    return LLMCondenser(llm, **kw)  # type: ignore[arg-type]


async def test_the_model_sees_the_history_and_the_message_and_its_reply_is_the_question() -> None:
    llm = FakeLLM(["Is sick leave for interns paid?"])
    result = await condenser(llm, when="always").condense(HISTORY, "Is that paid?")
    assert result.text == "Is sick leave for interns paid?"
    assert not result.skipped and not result.cached
    (call,) = llm.calls
    prompt = "\n".join(m.content for m in call)
    for needed in ("Can contract staff take sick leave?", "What about interns?", "Is that paid?"):
        assert needed in prompt
    assert "Interns get 5 days" in prompt  # the answers too: they name the topic


async def test_no_history_means_no_model_call() -> None:
    llm = FakeLLM()
    result = await condenser(llm, when="always").condense([], "What is the leave policy?")
    assert (result.text, result.skipped) == ("What is the leave policy?", True)
    assert llm.calls == [] and result.input_tokens == 0


@pytest.mark.parametrize(
    ("message", "standalone"),
    [
        ("What is the notice period for contract staff in the UK office?", True),
        ("Is that paid?", False),
        ("What about interns?", False),
        ("And for managers?", False),
        ("How long does it take?", False),
        ("Tell me more", False),
    ],
)
def test_the_cheap_check_for_a_message_that_stands_alone(message: str, standalone: bool) -> None:
    assert looks_standalone(message) is standalone


async def test_in_auto_mode_a_standalone_message_skips_the_model() -> None:
    llm = FakeLLM()
    msg = "What is the notice period for contract staff in the UK office?"
    result = await condenser(llm, when="auto").condense(HISTORY, msg)
    assert (result.text, result.skipped) == (msg, True) and llm.calls == []
    forced = FakeLLM(["rewritten"])
    assert (await condenser(forced, when="always").condense(HISTORY, msg)).text == "rewritten"


async def test_a_repeated_rewrite_comes_from_the_cache() -> None:
    llm = FakeLLM(["Is sick leave for interns paid?"])
    c = condenser(llm, when="always")
    first = await c.condense(HISTORY, "Is that paid?")
    again = await c.condense(HISTORY, "Is that paid?")
    assert again.text == first.text and again.cached and again.input_tokens == 0
    assert len(llm.calls) == 1
    other = FakeLLM(["Is sick leave for managers paid?"])
    c2 = condenser(other, when="always")
    await c2.condense(HISTORY[:1], "Is that paid?")  # other history: another key
    assert len(other.calls) == 1


async def test_only_the_last_turns_are_shown() -> None:
    llm = FakeLLM(["x"])
    many = [Turn(f"q{n}", f"a{n}", ()) for n in range(10)]
    await condenser(llm, when="always", history_turns=2).condense(many, "and then?")
    prompt = "\n".join(m.content for m in llm.calls[0])
    assert "q9" in prompt and "q8" in prompt and "q7" not in prompt


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('"Is sick leave for interns paid?"', "Is sick leave for interns paid?"),
        ("Standalone question: Is sick leave for interns paid?", "Is sick leave for interns paid?"),
        (
            "  Is sick leave for interns paid?\n\nNote: I added the topic.",
            "Is sick leave for interns paid?",
        ),
        ("", "Is that paid?"),
        ("x " * 400, "Is that paid?"),  # a runaway reply is not a question
    ],
)
async def test_the_reply_is_cleaned_and_a_bad_one_falls_back_to_the_message(
    reply: str, expected: str
) -> None:
    result = await condenser(FakeLLM([reply]), when="always").condense(HISTORY, "Is that paid?")
    assert result.text == expected


async def test_the_cost_of_the_rewrite_is_reported() -> None:
    reply = MeteredCompletion(
        "Is sick leave for interns paid?", 120, 9, "m", "stop", cost_usd=0.0004
    )
    result = await condenser(FakeLLM([reply]), when="always").condense(HISTORY, "Is that paid?")
    assert (result.input_tokens, result.output_tokens, result.cost_usd) == (120, 9, 0.0004)
    plain = await condenser(
        FakeLLM([Completion("a b", 7, 2, "m", "stop")]), when="always"
    ).condense(HISTORY, "Is that paid?")
    assert plain.cost_usd is None and plain.input_tokens == 7
