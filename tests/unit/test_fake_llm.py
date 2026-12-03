"""Tests for the scripted FakeLLM."""

from __future__ import annotations

import pytest

from ragkit import registry
from ragkit.generate.llm.fake import FakeLLM
from ragkit.models import Completion, Message
from ragkit.ports import LLMClient


async def test_returns_scripted_responses_in_order() -> None:
    llm = FakeLLM(["first", "second"])
    one = await llm.complete([Message("user", "q1")], max_tokens=10)
    two = await llm.complete([Message("user", "q2")], max_tokens=10)
    assert (one.text, two.text) == ("first", "second")
    assert isinstance(one, Completion)
    assert one.model_id == llm.model_id
    assert one.finish_reason == "stop"
    assert one.output_tokens > 0
    assert one.input_tokens > 0


async def test_records_the_messages_it_received() -> None:
    llm = FakeLLM(["a", "b"])
    first = [Message("system", "be brief"), Message("user", "hello")]
    second = [Message("user", "again")]
    await llm.complete(first, max_tokens=5)
    await llm.complete(second, max_tokens=5)
    assert llm.calls == [tuple(first), tuple(second)]


async def test_script_exhausted_raises_instead_of_inventing_output() -> None:
    llm = FakeLLM(["only"])
    await llm.complete([Message("user", "x")], max_tokens=5)
    with pytest.raises(RuntimeError, match="script exhausted"):
        await llm.complete([Message("user", "y")], max_tokens=5)


async def test_default_response_is_used_when_script_runs_out() -> None:
    llm = FakeLLM(["one"], default="fallback")
    await llm.complete([Message("user", "x")], max_tokens=5)
    out = await llm.complete([Message("user", "y")], max_tokens=5)
    assert out.text == "fallback"


async def test_scripted_completion_objects_are_returned_as_is() -> None:
    scripted = Completion("custom", 7, 3, "other-model", "length")
    llm = FakeLLM([scripted])
    assert await llm.complete([Message("user", "x")], max_tokens=5) is scripted


async def test_stream_yields_the_scripted_text_in_order_and_records_messages() -> None:
    llm = FakeLLM(["The leave policy [1] applies."])
    messages = [Message("user", "what applies?")]
    pieces = [piece async for piece in llm.stream(messages, max_tokens=20)]
    assert len(pieces) > 1
    assert "".join(pieces) == "The leave policy [1] applies."
    assert llm.calls == [tuple(messages)]


def test_satisfies_the_llm_port_and_is_registered() -> None:
    assert isinstance(FakeLLM([]), LLMClient)
    made = registry.create("llm", {"type": "fake", "responses": ["hi"]})
    assert isinstance(made, FakeLLM)
