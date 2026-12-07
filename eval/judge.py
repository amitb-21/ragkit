"""The LLM judge (design 13.3): a correctness score of 0, 1 or 2 against the reference answer, and,
for an answer with its sources, whether each sentence is supported by them (faithfulness, design
12.4: measured by something other than the verifier that enforces it).

A judge is a model with biases. Its scores mean something only after its agreement with a person's
labels has been measured (``ragkit eval judge-agreement``), again after every change of judge model
or prompt. Abstentions are scored by rule, without a call: 2 for a question that cannot be
answered, 0 for one that can.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ragkit import registry
from ragkit.config import AppConfig, LLMConfig
from ragkit.generate.context import contain_source_text
from ragkit.generate.llm.factory import build_llm
from ragkit.generate.verify import (
    SentencePlan,
    VerificationError,
    completion_usage,
    parse_verdicts,
    strip_markers,
)
from ragkit.models import Answer, Grades, Message
from ragkit.ports import Gradable, LLMClient
from ragkit.registry import register

_PROMPTS = Path(__file__).parent / "prompts"
_JSON = re.compile(r"\{.*\}", re.DOTALL)
UNANSWERABLE = "(The question cannot be answered from the documents.)"
SCORE_TOKENS = 150  # a score and one sentence of reason


class JudgeError(ValueError):
    """The judge's reply gives no grade. Never read as any particular score."""

    def __init__(self, message: str, usage: Mapping[str, float] | None = None) -> None:
        super().__init__(message)
        self.usage = dict(usage or {})  # of the calls made for this answer, which were paid for


def load_prompt(version: str) -> tuple[str, str]:
    """The system and user parts of ``eval/prompts/<version>.txt``."""
    available = sorted(path.stem for path in _PROMPTS.glob("*.txt"))
    if version not in available:
        raise ValueError(f"unknown judge prompt {version!r}; available: {', '.join(available)}")
    text = (_PROMPTS / f"{version}.txt").read_text(encoding="utf-8")
    system, _, user = text.partition("\nUSER:\n")
    return system.removeprefix("SYSTEM:\n").strip(), user.strip()


def _score(reply: str) -> tuple[int, str]:
    found = _JSON.search(reply)
    try:
        data: Any = json.loads(found[0]) if found else None
    except json.JSONDecodeError:
        data = None
    score = data.get("score") if isinstance(data, dict) else None
    if type(score) is not int or score not in (0, 1, 2):
        raise JudgeError(f"the judge's reply gives no score of 0, 1 or 2: {reply[:80]!r}")
    return score, str(data.get("reason", ""))


def _add(usage: Mapping[str, float], more: Mapping[str, float]) -> dict[str, float]:
    return {name: usage.get(name, 0) + more.get(name, 0) for name in {**usage, **more}}


@register("judge", "llm-judge")
class LLMJudge:
    def __init__(
        self,
        llm: LLMClient,
        correctness_prompt: str = "judge_correctness_v1",
        faithfulness_prompt: str = "judge_faithfulness_v1",
    ) -> None:
        self.llm = llm
        self.correctness = load_prompt(correctness_prompt)
        self.faithfulness = load_prompt(faithfulness_prompt)

    @property
    def model_id(self) -> str:
        return self.llm.model_id

    async def grade(self, item: Gradable, answer: Answer) -> Grades:
        """Correctness always; faithfulness when the answer comes with the sources it was given."""
        if answer.status == "not_found":
            return Grades(0 if item.answerable else 2, "abstained", rule_graded=True)
        system, user = self.correctness
        user = user.format(
            question=item.question,
            gold=item.answer if item.answerable else f"{item.answer} {UNANSWERABLE}",
            answer=strip_markers(answer.text),
        )
        completion = await self.llm.complete(
            [Message("system", system), Message("user", user)],
            max_tokens=SCORE_TOKENS,
            temperature=0.0,
        )
        usage = completion_usage(completion)
        try:
            score, reason = _score(completion.text)
            sentences, more = await self._support(item.question, answer)
        except JudgeError as error:
            raise JudgeError(str(error), _add(usage, error.usage)) from error
        usage = _add(usage, more)
        return Grades(score, reason, sentences=sentences, usage=usage)

    async def _support(
        self, question: str, answer: Answer
    ) -> tuple[Sequence[tuple[str, tuple[int, ...], bool]], dict[str, float]]:
        if not answer.context:
            return (), {}
        cited = dict(enumerate(answer.context, start=1))
        plan = SentencePlan(answer.text, cited)
        # a sentence of citation markers alone claims nothing, so nothing supports it
        asked = [
            i
            for i, sources in enumerate(plan.sources)
            if sources is not None and strip_markers(plan.sentences[i])
        ]
        if not asked:
            return plan.result({}, {}).sentences, {}
        shown = sorted({n for i in asked for n in plan.sources[i] or ()})
        sources = "\n".join(
            f"[{n}] {contain_source_text(cited[n].embed_text or cited[n].text)}" for n in shown
        )
        claims = "\n".join(
            f"{position}. (sources: {', '.join(map(str, plan.sources[i] or ()))}) "
            f"{contain_source_text(strip_markers(plan.sentences[i]))}"
            for position, i in enumerate(asked, start=1)
        )
        system, user = self.faithfulness
        user = user.format(
            question=question,
            sources=sources,
            sentences=claims,
            count=f"exactly {len(asked)} verdict{'s' if len(asked) > 1 else ''}",
        )
        completion = await self.llm.complete(
            [Message("system", system), Message("user", user)],
            max_tokens=max(64, 12 * len(asked)),
            temperature=0.0,
        )
        try:
            flags = parse_verdicts(completion.text, len(asked))
        except VerificationError as error:
            raise JudgeError(str(error), completion_usage(completion)) from error
        verdicts = dict(zip(asked, flags, strict=True))
        return plan.result(verdicts, {}).sentences, completion_usage(completion)


def judge_llm_settings(config: AppConfig) -> LLMConfig:
    """The judge's model. Without a key of its own it uses the answer model's, but only on the same
    server: a key is never sent anywhere else."""
    own = config.eval.judge.llm
    same_server = own.base_url.rstrip("/") == config.llm.base_url.rstrip("/")
    if own.api_key is None and own.use_api_key and same_server:
        return own.model_copy(update={"api_key": config.llm.api_key})
    return own


def build_judge(config: AppConfig, llm: LLMClient | None = None) -> LLMJudge:
    section = config.eval.judge
    if section.type != "llm-judge":
        raise ValueError(f"unknown judge type {section.type!r}; use llm-judge")
    judge: LLMJudge = registry.create(
        "judge",
        {
            "type": section.type,
            "llm": llm if llm is not None else build_llm(judge_llm_settings(config)),
            "correctness_prompt": section.correctness_prompt,
            "faithfulness_prompt": section.faithfulness_prompt,
        },
    )
    return judge
