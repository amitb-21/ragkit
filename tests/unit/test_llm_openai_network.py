"""Streaming against the real OpenAI API, to catch what the hand-written fixtures cannot.

Marked ``network``, so the default run excludes it. It is a **paid** call: at most about
$0.00004 per run with gpt-6-luna. Note that ``pytest -m network`` includes it. The key comes from
``RAG__LLM__API_KEY`` in the environment or ``.env``.

Run with: uv run pytest -m network tests/unit/test_llm_openai_network.py -s
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ragkit.config import load_config
from ragkit.generate.llm.factory import build_llm
from ragkit.generate.llm.openai_compat import OpenAICompatibleClient
from ragkit.models import Message

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.network
async def test_a_real_completion_streams_in_order_and_is_counted() -> None:
    config = load_config(ROOT / "configs" / "base.yaml", env_file=ROOT / ".env")
    assert config.llm.model == "gpt-6-luna"
    assert config.llm.api_key is not None, "set RAG__LLM__API_KEY in .env"
    llm = build_llm(config.llm)
    assert isinstance(llm, OpenAICompatibleClient)
    ask = [Message("user", "Count from 1 to 12. Reply with only the numbers, separated by spaces.")]
    try:
        pieces = [piece async for piece in llm.stream(ask, max_tokens=60)]
    finally:
        await llm.aclose()

    assert len(pieces) > 1  # it really arrived in parts
    assert [int(n) for n in re.findall(r"\d+", "".join(pieces))] == list(range(1, 13))
    totals = llm.totals
    print(f"\n{len(pieces)} pieces; {totals}")
    assert (totals.calls, totals.unpriced_calls) == (1, 0)
    assert totals.input_tokens > 0
    assert len(range(1, 13)) <= totals.output_tokens <= 60
    assert totals.cost_usd is not None and 0 < totals.cost_usd < 0.00004
