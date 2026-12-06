"""Condensing a follow-up message into a standalone question (design 11.7): "Is that paid?" with
the earlier turns becomes "Is sick leave for interns paid?". Retrieval, reranking and abstention
then use the standalone question."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict
from collections.abc import Sequence
from typing import Literal

from ragkit.generate.llm.base import MeteredCompletion
from ragkit.generate.prompts import load_template
from ragkit.models import Condensed, Message, Turn
from ragkit.ports import LLMClient

_log = logging.getLogger(__name__)

# Words that make a message depend on the conversation. The cheap check of the design: a message
# with none of them, and of ordinary length, is taken to stand alone.
_DEPENDENT = frozenset(
    [
        "it",
        "its",
        "they",
        "them",
        "their",
        "he",
        "him",
        "his",
        "she",
        "her",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "one",
        "ones",
        "also",
        "another",
        "other",
        "former",
        "latter",
        "same",
        "such",
        "then",
        "too",
    ]
)
_OPENERS = ("and ", "what about", "how about", "but ", "so ", "or ", "also ", "tell me more")
_MIN_WORDS = 5
_MAX_REPLY_WORDS = 120  # longer than any question: the model answered or rambled instead
_PREFIX = re.compile(r"^(standalone question|question|rewritten question)\s*:\s*", re.IGNORECASE)
_WORD = re.compile(r"[a-z']+")


def looks_standalone(message: str) -> bool:
    """Whether ``message`` plausibly makes sense without the conversation."""
    lowered = message.strip().lower()
    words = _WORD.findall(lowered)
    if len(words) < _MIN_WORDS or lowered.startswith(_OPENERS):
        return False
    return not _DEPENDENT.intersection(words)


def _clean(reply: str) -> str:
    """The first non-empty line, without a label or quotes."""
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    text = _PREFIX.sub("", lines[0]).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


class LLMCondenser:
    """``when="auto"`` skips the model for a message that looks standalone; ``"always"`` rewrites
    every follow-up (for measuring). Rewrites are cached by history and message. A reply that is
    empty or not a question-sized line falls back to the message itself."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        when: Literal["auto", "always"] = "auto",
        prompt: str = "condense_v1",
        history_turns: int = 3,
        max_tokens: int = 100,
        cache_size: int = 1000,
    ) -> None:
        if history_turns <= 0 or max_tokens <= 0 or cache_size <= 0:
            raise ValueError("history_turns, max_tokens and cache_size must be positive")
        self._llm = llm
        self._when = when
        self._template = load_template(prompt)
        self._turns = history_turns
        self._max_tokens = max_tokens
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_size = cache_size

    @staticmethod
    def _render(history: Sequence[Turn]) -> str:
        return "\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in history)

    async def condense(self, history: Sequence[Turn], message: str) -> Condensed:
        if not history or (self._when == "auto" and looks_standalone(message)):
            return Condensed(message, skipped=True)
        shown = list(history)[-self._turns :]
        rendered = self._render(shown)
        key = hashlib.sha256(f"{rendered}\x00{message}".encode()).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return Condensed(self._cache[key], cached=True)
        values = {"history": rendered, "message": message}
        user = re.sub(r"\{(history|message)\}", lambda m: values[m[1]], self._template.user)

        completion = await self._llm.complete(
            (Message("system", self._template.system), Message("user", user)),
            max_tokens=self._max_tokens,
            temperature=0.0,
        )
        text = _clean(completion.text)
        if not text or len(text.split()) > _MAX_REPLY_WORDS:
            _log.warning("the condenser's reply was unusable; the message is used as it is")
            text = message
        self._cache[key] = text
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        cost = completion.cost_usd if isinstance(completion, MeteredCompletion) else None
        return Condensed(
            text,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            cost_usd=cost,
        )
