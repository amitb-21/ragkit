"""What every LLM adapter shares (design 12.3): a concurrency limit, retries with exponential
backoff and jitter, token accounting and cost from a price table."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from ragkit.models import Completion


class LLMError(ValueError):
    """A request that failed for good. The message never contains a key."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RetryableError(Exception):
    """A failure worth another attempt: rate limit, server error or no connection."""

    def __init__(self, error: LLMError, retry_after_s: float | None = None) -> None:
        super().__init__(str(error))
        self.error = error
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class ModelPrice:
    """US dollars per million tokens."""

    input: float
    cached_input: float
    cache_write: float
    output: float


@dataclass(frozen=True)
class Usage:
    input_tokens: int  # all prompt tokens, including those read from or written to a cache
    output_tokens: int  # including reasoning tokens, which are billed as output
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0


def cost_usd(usage: Usage, price: ModelPrice | None) -> float | None:
    """The cost of a call, or ``None`` if the model has no price: unknown is not free."""
    if price is None:
        return None
    plain = max(usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens, 0)
    return (
        plain * price.input
        + usage.cached_input_tokens * price.cached_input
        + usage.cache_write_tokens * price.cache_write
        + usage.output_tokens * price.output
    ) / 1_000_000


@dataclass(frozen=True)
class MeteredCompletion(Completion):
    """A completion that also says what it cost."""

    cached_input_tokens: int = 0
    cost_usd: float | None = None


@dataclass
class UsageTotals:
    """Everything one client has used. ``cost_usd`` covers priced calls only; ``unpriced_calls``
    counts those whose cost is unknown (no price, no usage reported, or cut off part-way)."""

    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    unpriced_calls: int = 0

    def add(self, usage: Usage | None, cost: float | None) -> None:
        self.calls += 1
        if usage is not None:
            self.input_tokens += usage.input_tokens
            self.cached_input_tokens += usage.cached_input_tokens
            self.output_tokens += usage.output_tokens
        if cost is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd += cost


class BaseLLMClient:
    """Adapters send requests through :meth:`_with_retries` while holding ``_limit``."""

    def __init__(
        self,
        model: str,
        *,
        prices: Mapping[str, ModelPrice] | None = None,
        max_concurrency: int = 4,
        max_retries: int = 4,
        retry_base_s: float = 0.5,
        retry_cap_s: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")
        if max_retries < 0:
            raise ValueError(f"max_retries must not be negative, got {max_retries}")
        self._model = model
        self._price = (prices or {}).get(model)
        self._limit = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries
        self._retry_base_s = retry_base_s
        self._retry_cap_s = retry_cap_s
        self._sleep = sleep
        self._rng = rng
        self.totals = UsageTotals()

    @property
    def model_id(self) -> str:
        return self._model

    def cost(self, usage: Usage) -> float | None:
        return cost_usd(usage, self._price)

    def _record(self, usage: Usage | None) -> float | None:
        cost = None if usage is None else self.cost(usage)
        self.totals.add(usage, cost)
        return cost

    def _delay(self, attempt: int, retry_after_s: float | None) -> float:
        if retry_after_s is not None:  # the server knows better than we do
            return min(max(retry_after_s, 0.0), self._retry_cap_s)
        backoff = min(self._retry_base_s * 2.0**attempt, self._retry_cap_s)
        return backoff * (0.5 + 0.5 * self._rng())  # jitter: clients do not retry in step

    async def _with_retries[T](self, attempt_once: Callable[[], Awaitable[T]]) -> T:
        attempt = 0
        while True:
            try:
                return await attempt_once()
            except RetryableError as retry:
                if attempt >= self._max_retries:
                    raise retry.error from retry.__cause__
                await self._sleep(self._delay(attempt, retry.retry_after_s))
                attempt += 1
