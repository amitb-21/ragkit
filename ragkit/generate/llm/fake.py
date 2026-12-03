"""A scripted LLM for tests: no model, no network."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence

from ragkit.models import Completion, Message
from ragkit.registry import register


def _count_words(text: str) -> int:
    return len(text.split())


@register("llm", "fake")
class FakeLLM:
    """Returns scripted responses in order and records every call's messages in ``calls``."""

    def __init__(
        self,
        responses: Sequence[str | Completion] = (),
        *,
        default: str | None = None,
        model_id: str = "fake-llm",
    ) -> None:
        self._responses = list(responses)
        self._default = default
        self._model_id = model_id
        self.calls: list[tuple[Message, ...]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def _next(self, messages: Sequence[Message]) -> Completion:
        self.calls.append(tuple(messages))
        if self._responses:
            scripted = self._responses.pop(0)
            if isinstance(scripted, Completion):
                return scripted
            text = scripted
        elif self._default is not None:
            text = self._default
        else:
            raise RuntimeError(f"FakeLLM script exhausted after {len(self.calls) - 1} call(s)")
        return Completion(
            text=text,
            input_tokens=sum(_count_words(m.content) for m in messages) or 1,
            output_tokens=_count_words(text) or 1,
            model_id=self._model_id,
            finish_reason="stop",
        )

    async def complete(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> Completion:
        return self._next(messages)

    async def stream(
        self, messages: Sequence[Message], *, max_tokens: int, temperature: float = 0.0
    ) -> AsyncIterator[str]:
        for piece in re.findall(r"\S+\s*|\s+", self._next(messages).text):
            yield piece
