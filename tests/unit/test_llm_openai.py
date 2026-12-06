"""The OpenAI-compatible client against recorded HTTP responses (design 12.3). The fixtures follow
the shapes in OpenAI's Chat Completions reference; no test touches the network."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from ragkit import registry
from ragkit.cli import app
from ragkit.config import AppConfig, load_config
from ragkit.generate.llm.base import LLMError, ModelPrice, Usage, cost_usd
from ragkit.generate.llm.factory import build_llm
from ragkit.generate.llm.openai_compat import OpenAICompatibleClient
from ragkit.models import Message
from ragkit.ports import LLMClient

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "llm"
BASE = "https://api.openai.com/v1"
URL = f"{BASE}/chat/completions"
KEY = "sk-proj-unit-test-key-0000"
PRICE = ModelPrice(input=0.10, cached_input=0.01, cache_write=0.125, output=0.50)
ASK = [Message("system", "Be brief."), Message("user", "When?")]


def completion_json() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((FIXTURES / "completion.json").read_text(encoding="utf-8"))
    return loaded


def ok() -> httpx.Response:
    return httpx.Response(200, json=completion_json())


def sse() -> httpx.Response:
    body = (FIXTURES / "stream.sse").read_bytes()
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def failure(status: int, message: str = "nope", **headers: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers)


class Sleeps(list[float]):
    async def __call__(self, seconds: float) -> None:
        self.append(seconds)


def client(sleeps: Sleeps | None = None, **options: Any) -> OpenAICompatibleClient:
    values: dict[str, Any] = {
        "model": "gpt-6-luna",
        "base_url": BASE,
        "api_key": KEY,
        "prices": {"gpt-6-luna": PRICE},
        "sleep": sleeps if sleeps is not None else Sleeps(),
        "rng": lambda: 1.0,
    }
    return OpenAICompatibleClient(**{**values, **options})


@pytest.fixture
def api() -> Iterator[respx.Route]:
    with respx.mock(assert_all_called=False) as router:
        yield router.post(URL)


# --- request and response -------------------------------------------------------------------


async def test_the_request_is_a_chat_completion(api: respx.Route) -> None:
    api.mock(return_value=ok())
    await client(reasoning_effort="none").complete(ASK, max_tokens=32)
    request = api.calls.last.request
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "model": "gpt-6-luna",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "When?"},
        ],
        "max_completion_tokens": 32,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }


async def test_older_servers_get_max_tokens_and_no_authorization_without_a_key(
    api: respx.Route,
) -> None:
    api.mock(return_value=ok())
    await client(api_key=None, max_tokens_param="max_tokens").complete(
        ASK, max_tokens=8, temperature=0.7
    )
    request = api.calls.last.request
    body = json.loads(request.content)
    assert body["max_tokens"] == 8 and "max_completion_tokens" not in body
    assert body["temperature"] == 0.7 and "reasoning_effort" not in body
    assert "authorization" not in request.headers


async def test_tokens_cost_and_the_reported_model_come_back(api: respx.Route) -> None:
    api.mock(return_value=ok())
    llm = client()
    done = await llm.complete(ASK, max_tokens=32)
    assert (done.text, done.finish_reason) == ("Within three days [1].", "stop")
    assert done.model_id == "gpt-6-luna-snapshot"  # as the provider reports it
    assert (done.input_tokens, done.output_tokens, done.cached_input_tokens) == (2000, 100, 1000)
    # 600 uncached, 1000 cached, 400 written to the cache, 100 output; dollars per million
    expected = (600 * 0.10 + 1000 * 0.01 + 400 * 0.125 + 100 * 0.50) / 1e6
    assert done.cost_usd == pytest.approx(expected)
    await llm.complete(ASK, max_tokens=32)
    assert (llm.totals.calls, llm.totals.input_tokens, llm.totals.output_tokens) == (2, 4000, 200)
    assert llm.totals.cost_usd == pytest.approx(2 * expected)
    assert llm.totals.unpriced_calls == 0


async def test_a_model_without_a_price_has_unknown_cost_not_zero(api: respx.Route) -> None:
    api.mock(return_value=ok())
    llm = client(prices={})
    assert (await llm.complete(ASK, max_tokens=8)).cost_usd is None
    assert (llm.totals.unpriced_calls, llm.totals.cost_usd) == (1, 0.0)


def test_cost_formula() -> None:
    assert cost_usd(Usage(1_000_000, 1_000_000), PRICE) == pytest.approx(0.60)
    assert cost_usd(Usage(10, 10), None) is None


# --- failures -------------------------------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_rate_limits_and_server_errors_are_retried_with_backoff(
    api: respx.Route, status: int
) -> None:
    api.mock(side_effect=[failure(status), failure(status), ok()])
    sleeps = Sleeps()
    done = await client(sleeps, retry_base_s=0.5).complete(ASK, max_tokens=8)
    assert done.text and api.call_count == 3
    assert sleeps == [0.5, 1.0]  # exponential; the jitter factor is 1 here


async def test_jitter_shortens_the_wait_and_retry_after_wins(api: respx.Route) -> None:
    api.mock(side_effect=[failure(500), failure(429, **{"retry-after": "7"}), ok()])
    sleeps = Sleeps()
    await client(sleeps, retry_base_s=2.0, rng=lambda: 0.0).complete(ASK, max_tokens=8)
    assert sleeps == [1.0, 7.0]  # half of 2 s, then what the server asked for


async def test_retries_run_out(api: respx.Route) -> None:
    api.mock(return_value=failure(503, "overloaded"))
    with pytest.raises(LLMError, match=r"503.*overloaded") as caught:
        await client(max_retries=2).complete(ASK, max_tokens=8)
    assert caught.value.status == 503 and api.call_count == 3


@pytest.mark.parametrize("status", [400, 401, 404])
async def test_client_errors_are_not_retried(api: respx.Route, status: int) -> None:
    api.mock(return_value=failure(status, "bad request body"))
    with pytest.raises(LLMError, match=rf"{status}.*bad request body"):
        await client().complete(ASK, max_tokens=8)
    assert api.call_count == 1


async def test_the_key_never_appears_in_errors_or_repr(api: respx.Route) -> None:
    api.mock(return_value=failure(401, f"Incorrect API key provided: sk-proj-un****0000 {KEY}"))
    llm = client()
    with pytest.raises(LLMError, match="RAG__LLM__API_KEY") as caught:
        await llm.complete(ASK, max_tokens=8)
    for text in (str(caught.value), repr(caught.value), repr(llm), repr(vars(llm))):
        assert KEY not in text and "sk-proj" not in text


async def test_a_timeout_uses_the_configured_limit_and_is_not_retried(api: respx.Route) -> None:
    api.mock(side_effect=httpx.ReadTimeout("slow"))
    llm = client(timeout_s=7)
    with pytest.raises(LLMError, match=r"timed out after 7"):
        await llm.complete(ASK, max_tokens=8)
    assert api.call_count == 1  # the provider may still be working on it, and billing it
    assert api.calls.last.request.extensions["timeout"]["read"] == 7
    assert llm.totals.unpriced_calls == 1


async def test_a_transport_error_with_no_message_still_says_what_happened(
    api: respx.Route,
) -> None:
    api.mock(side_effect=httpx.RemoteProtocolError(""))
    with pytest.raises(LLMError, match=r"failed: RemoteProtocolError"):
        await client().complete(ASK, max_tokens=8)


async def test_a_failed_connection_is_retried(api: respx.Route) -> None:
    api.mock(side_effect=[httpx.ConnectError("refused"), ok()])
    assert (await client().complete(ASK, max_tokens=8)).text
    assert api.call_count == 2


async def test_a_reply_that_is_not_a_completion_is_an_error(api: respx.Route) -> None:
    api.mock(return_value=httpx.Response(200, text="<html>proxy</html>"))
    with pytest.raises(LLMError, match="not a chat completion"):
        await client().complete(ASK, max_tokens=8)


def test_a_key_is_not_sent_in_the_clear_to_another_machine() -> None:
    with pytest.raises(ValueError, match="https"):
        client(base_url="http://llm.example.com/v1")
    client(base_url="http://localhost:11434/v1")
    client(base_url="http://llm.example.com/v1", api_key=None)


# --- concurrency ----------------------------------------------------------------------------


async def test_no_more_than_max_concurrency_requests_are_in_flight(api: respx.Route) -> None:
    running = peak = 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1
        return ok()

    api.mock(side_effect=slow)
    llm = client(max_concurrency=2)
    await asyncio.gather(*(llm.complete(ASK, max_tokens=8) for _ in range(7)))
    assert peak == 2 and api.call_count == 7


# --- streaming ------------------------------------------------------------------------------


async def test_streaming_yields_the_pieces_in_order_and_counts_them(api: respx.Route) -> None:
    api.mock(return_value=sse())
    llm = client()
    pieces = [piece async for piece in llm.stream(ASK, max_tokens=8)]
    assert pieces == ["Within ", "three ", "days."]
    body = json.loads(api.calls.last.request.content)
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert (llm.totals.input_tokens, llm.totals.output_tokens) == (50, 3)
    assert llm.totals.cost_usd == pytest.approx((50 * 0.10 + 3 * 0.50) / 1e6)


async def test_a_stream_is_retried_before_it_starts_and_not_after_a_400(api: respx.Route) -> None:
    api.mock(side_effect=[failure(429), sse()])
    assert len([p async for p in client().stream(ASK, max_tokens=8)]) == 3
    api.mock(side_effect=[failure(400, "bad")])
    with pytest.raises(LLMError, match=r"400.*bad"):
        async for _ in client().stream(ASK, max_tokens=8):
            pass


async def test_a_stream_cut_short_is_an_error_with_unknown_cost(api: respx.Route) -> None:
    cut = (FIXTURES / "stream.sse").read_bytes().split(b"\n\n")[:3]
    api.mock(return_value=httpx.Response(200, content=b"\n\n".join(cut) + b"\n\n"))
    llm = client()
    got: list[str] = []
    with pytest.raises(LLMError, match="ended early"):
        async for piece in llm.stream(ASK, max_tokens=8):
            got.append(piece)
    assert got == ["Within ", "three "]
    assert (llm.totals.calls, llm.totals.unpriced_calls) == (1, 1)


# --- configuration and the command line -----------------------------------------------------


def test_the_default_llm_is_openai_with_a_price_for_its_model() -> None:
    llm = AppConfig().llm
    assert (llm.base_url, llm.model) == (BASE, "gpt-6-luna")
    assert llm.prices[llm.model].model_dump() == {
        "input_usd_per_mtok": 0.10,
        "cached_input_usd_per_mtok": 0.01,
        "cache_write_usd_per_mtok": 0.125,
        "output_usd_per_mtok": 0.50,
    }


async def test_the_client_is_built_from_config(
    api: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.mock(return_value=ok())
    monkeypatch.setenv("RAG__LLM__API_KEY", KEY)
    llm = build_llm(load_config(ROOT / "configs" / "base.yaml").llm)
    assert isinstance(llm, LLMClient) and llm.model_id == "gpt-6-luna"
    done = await llm.complete(ASK, max_tokens=8)
    assert done.cost_usd is not None and done.cost_usd > 0
    assert api.calls.last.request.headers["authorization"] == f"Bearer {KEY}"
    assert "openai-compatible" in registry.available("llm")


async def test_the_ollama_config_stays_local_and_never_sends_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG__LLM__API_KEY", KEY)
    cfg = load_config(ROOT / "configs" / "ollama.yaml")
    assert cfg.llm.base_url == "http://localhost:11434/v1"
    with respx.mock as router:
        route = router.post("http://localhost:11434/v1/chat/completions").mock(return_value=ok())
        done = await build_llm(cfg.llm).complete(ASK, max_tokens=8)
        request = route.calls.last.request
    assert "authorization" not in request.headers
    assert "max_tokens" in json.loads(request.content)
    assert done.cost_usd == 0.0


def test_cli_llm_ping_prints_the_estimate_reply_tokens_and_cost(
    api: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.mock(return_value=ok())
    monkeypatch.setenv("RAG__LLM__API_KEY", KEY)
    result = CliRunner().invoke(app, ["llm-ping"])
    assert result.exit_code == 0, result.output
    for text in ("gpt-6-luna", "estimated cost", "Within three days", "input 2000", "output 100"):
        assert text in result.output
    assert "cost: $0.000170" in result.output
    assert KEY not in result.output


def test_cli_llm_ping_reports_a_refused_key_without_showing_it(
    api: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.mock(return_value=failure(401, f"Incorrect API key provided: {KEY}"))
    monkeypatch.setenv("RAG__LLM__API_KEY", KEY)
    result = CliRunner().invoke(app, ["llm-ping"])
    assert result.exit_code == 1
    assert "error:" in result.output and KEY not in result.output
