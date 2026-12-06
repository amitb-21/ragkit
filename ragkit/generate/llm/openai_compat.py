"""Chat completions over HTTP (design 12.3): OpenAI, other hosted APIs, vLLM and Ollama differ
only in ``base_url`` and a few settings."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from ragkit.generate.llm.base import (
    BaseLLMClient,
    LLMError,
    MeteredCompletion,
    ModelPrice,
    RetryableError,
    Usage,
)
from ragkit.models import Message
from ragkit.registry import register

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_KEY_LIKE = re.compile(r"sk-[A-Za-z0-9_\-*]+")


@register("llm", "openai-compatible")
class OpenAICompatibleClient(BaseLLMClient):
    """``options`` are those of :class:`BaseLLMClient` (concurrency, retries, backoff)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | SecretStr | None = None,
        timeout_s: float = 60.0,
        max_tokens_param: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens",
        reasoning_effort: str | None = None,
        prices: Mapping[str, ModelPrice] | None = None,
        **options: Any,
    ) -> None:
        super().__init__(model, prices=prices, **options)
        key = SecretStr(api_key) if isinstance(api_key, str) else api_key
        parts = urlsplit(base_url)
        if key is not None and parts.scheme != "https" and parts.hostname not in _LOCAL_HOSTS:
            raise ValueError(f"an API key is only sent over https or to this machine: {base_url}")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = key
        self._timeout_s = timeout_s
        self._max_tokens_param = max_tokens_param
        self._reasoning_effort = reasoning_effort
        self._http = httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        await self._http.aclose()

    def _payload(
        self, messages: Sequence[Message], max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            self._max_tokens_param: max_tokens,
            "temperature": temperature,
        }
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort
        return payload

    def _redact(self, text: str) -> str:
        if self._key is not None and self._key.get_secret_value():
            text = text.replace(self._key.get_secret_value(), "[redacted]")
        return _KEY_LIKE.sub("[redacted]", text)

    def _refusal(self, response: httpx.Response) -> LLMError:
        try:
            detail = str(response.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            detail = response.text[:300]
        hint = " (check RAG__LLM__API_KEY)" if response.status_code in (401, 403) else ""
        message = f"{self._url} answered {response.status_code}{hint}: {self._redact(detail)}"
        return LLMError(message, response.status_code)

    async def _send(self, payload: dict[str, Any], *, stream: bool) -> httpx.Response:
        """One attempt. A successful streamed response is returned open."""
        headers = {}
        if self._key is not None:
            headers["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        request = self._http.build_request("POST", self._url, json=payload, headers=headers)
        try:
            response = await self._http.send(request, stream=stream)
            if response.status_code >= 400:
                await response.aread()
                await response.aclose()
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:  # nothing was sent
            raise RetryableError(LLMError(f"cannot connect to {self._url}: {error}")) from error
        except httpx.TimeoutException as error:
            # Not retried: the provider may still be generating, and a second request is billed too.
            self._record(None)
            raise LLMError(
                f"request to {self._url} timed out after {self._timeout_s:g} s"
            ) from error
        except httpx.HTTPError as error:
            self._record(None)
            detail = self._redact(str(error))
            kind = type(error).__name__  # some transport errors carry no message at all
            raise LLMError(
                f"request to {self._url} failed: {kind}{': ' + detail if detail else ''}"
            ) from error
        if response.status_code == 429 or response.status_code >= 500:
            after = response.headers.get("retry-after", "")
            seconds = float(after) if after.replace(".", "", 1).isdigit() else None
            raise RetryableError(self._refusal(response), seconds)
        if response.status_code >= 400:
            raise self._refusal(response)
        return response

    @staticmethod
    def _usage(data: Any) -> Usage | None:
        if not isinstance(data, dict) or "prompt_tokens" not in data:
            return None
        details = data.get("prompt_tokens_details") or {}
        return Usage(
            input_tokens=int(data["prompt_tokens"]),
            output_tokens=int(data.get("completion_tokens", 0)),
            cached_input_tokens=int(details.get("cached_tokens") or 0),
            cache_write_tokens=int(details.get("cache_write_tokens") or 0),
        )

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> MeteredCompletion:
        payload = self._payload(messages, max_tokens, temperature)
        async with self._limit:
            response = await self._with_retries(lambda: self._send(payload, stream=False))
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            usage = self._usage(data.get("usage"))
            model = str(data.get("model") or self.model_id)
            finish = str(choice.get("finish_reason") or "")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            self._record(None)
            raise LLMError(f"{self._url} sent a reply that is not a chat completion") from error
        cost = self._record(usage)
        counted = usage or Usage(0, 0)
        return MeteredCompletion(
            text=text,
            input_tokens=counted.input_tokens,
            output_tokens=counted.output_tokens,
            model_id=model,
            finish_reason=finish,
            cached_input_tokens=counted.cached_input_tokens,
            cost_usd=cost,
        )

    async def stream(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> AsyncIterator[str]:
        """The reply piece by piece; its tokens and cost are added to ``totals`` at the end."""
        payload = self._payload(messages, max_tokens, temperature)
        payload |= {"stream": True, "stream_options": {"include_usage": True}}
        async with self._limit:
            response = await self._with_retries(lambda: self._send(payload, stream=True))
            usage: Usage | None = None
            try:
                finished = False
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        finished = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        detail = self._redact(str(chunk["error"]))
                        raise LLMError(f"{self._url} failed while streaming: {detail}")
                    usage = self._usage(chunk.get("usage")) or usage
                    for choice in chunk.get("choices") or []:
                        piece = (choice.get("delta") or {}).get("content")
                        if piece:
                            yield piece
                if not finished:
                    raise LLMError(f"the stream from {self._url} ended early")
            except (httpx.HTTPError, ValueError, AttributeError, TypeError) as error:
                if isinstance(error, LLMError):
                    raise
                raise LLMError(f"the stream from {self._url} broke off: {error}") from error
            finally:
                await response.aclose()
                self._record(usage)  # also when the reader stops early
