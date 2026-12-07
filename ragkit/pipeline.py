"""The question-answering pipeline (design 6.4): retrieve, optionally rerank, build the prompt,
generate, read the citations and optionally verify them. Usable without any service::

    pipeline = RAGPipeline.from_config(load_config("rag.yaml"))
    answer = await pipeline.answer(Query("How do I ...?", "docs"))

The pipeline abstains, without calling the LLM, when nothing is retrieved or when the best reranker
score is below ``generation.abstain_threshold`` (set by ``ragkit eval calibrate-abstention``); it
also abstains when the model replies ``NOT_FOUND``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ragkit.config import AppConfig
from ragkit.generate.citations import ParsedAnswer, parse_answer
from ragkit.generate.context import PromptBuilder, source_title
from ragkit.generate.llm.base import MeteredCompletion
from ragkit.models import (
    Answer,
    Chunk,
    Citation,
    Completion,
    Condensed,
    Message,
    Query,
    Turn,
    Verification,
)
from ragkit.obs.tracing import Trace, Tracer
from ragkit.ports import (
    CitationVerifier,
    LLMClient,
    QuestionCondenser,
    Reranker,
    Retriever,
    SessionStore,
)
from ragkit.tokenize import create_tokenizer

_log = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "Not found in the documents."


@dataclass(frozen=True)
class PipelineConfig:
    candidates: int = 40  # chunks asked of the retriever
    context_chunks: int = 5  # chunks the reranker keeps
    max_answer_tokens: int = 500
    temperature: float = 0.0
    abstain_threshold: float | None = None  # best reranker score below this: no LLM call
    verify_policy: str = "flag"  # flag | remove | regenerate: what to do with unsupported sentences

    def __post_init__(self) -> None:
        if self.verify_policy not in ("flag", "remove", "regenerate"):
            raise ValueError(
                f"verify_policy must be flag, remove or regenerate, got {self.verify_policy!r}"
            )


def _citation(number: int, chunk: Chunk) -> Citation:
    return Citation(
        n=number,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=source_title(chunk),
        section=" > ".join(chunk.heading_path),
        start=chunk.start,
        end=chunk.end,
    )


def _usage(completion: Completion) -> dict[str, float]:
    usage: dict[str, float] = {
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
    }
    if isinstance(completion, MeteredCompletion) and completion.cost_usd is not None:
        usage["cost_usd"] = completion.cost_usd
    return usage


def _not_found(
    trace: Trace,
    usage: Mapping[str, float] | None = None,
    standalone: str = "",
    context: Sequence[Chunk] = (),
    top_score: float | None = None,
    verification: Verification | None = None,
) -> Answer:
    return Answer(
        status="not_found",
        text=NOT_FOUND_ANSWER,
        timings_ms=trace.timings_ms(),
        usage=usage or {},
        trace_id=trace.trace_id,
        standalone_question=standalone,
        top_score=top_score,
        context=context,
        verification=verification,
    )


def _supported(citations: Sequence[Citation], verification: Verification) -> list[Citation]:
    """A citation is supported if at least one sentence that cites it is."""
    verdicts: dict[int, bool] = {}
    for _, numbers, supported in verification.sentences:
        for n in numbers:
            verdicts[n] = verdicts.get(n, False) or supported
    return [replace(c, supported=verdicts.get(c.n)) for c in citations]


def _add_usage(usage: dict[str, float], more: Mapping[str, float], prefix: str = "") -> None:
    for name, value in more.items():
        usage[prefix + name] = usage.get(prefix + name, 0) + value


_FEEDBACK = """Some sentences of your answer are not supported by the sources:
{sentences}

Answer the question again using only what the sources state, citing them as before. Leave out
anything they do not support. If they do not contain the answer, reply exactly: NOT_FOUND"""


def _condense_usage(condensed: Condensed) -> dict[str, float]:
    usage: dict[str, float] = {}
    if condensed.input_tokens or condensed.output_tokens:
        usage["condense_input_tokens"] = condensed.input_tokens
        usage["condense_output_tokens"] = condensed.output_tokens
    if condensed.cost_usd is not None:
        usage["condense_cost_usd"] = condensed.cost_usd
    return usage


class RAGPipeline:
    """``retriever`` takes the collection name in ``Query.collection``."""

    def __init__(
        self,
        retriever: Retriever,
        prompt: PromptBuilder,
        llm: LLMClient,
        config: PipelineConfig,
        *,
        reranker: Reranker | None = None,
        verifier: CitationVerifier | None = None,
        tracer: Tracer | None = None,
        sessions: SessionStore | None = None,
        condenser: QuestionCondenser | None = None,
        history_turns: int = 3,
        answer_turns: int = 2,
    ) -> None:
        self.sessions = sessions
        self.condenser = condenser
        self.history_turns = history_turns  # turns read from the session store
        self.answer_turns = answer_turns  # of those, shown to the answer prompt
        self.retriever = retriever
        self.prompt = prompt
        self.llm = llm
        self.config = config
        self.reranker = reranker
        self.verifier = verifier
        self.tracer = tracer or Tracer()

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        *,
        llm: LLMClient | None = None,
        tracer: Tracer | None = None,
        sessions: bool = True,
    ) -> RAGPipeline:
        """The pipeline a configuration describes. ``llm`` replaces the configured client;
        ``sessions=False`` leaves out the session store (nothing is stored, no file is made) but
        keeps rewriting, for callers that pass each question's history themselves."""
        # The composition root: the only place here that knows how adapters are built.
        from ragkit.generate.llm.factory import build_llm
        from ragkit.generate.verify import build_verifier
        from ragkit.retrieve.factory import CollectionRetriever
        from ragkit.retrieve.rerank import build_reranker

        reranker = build_reranker(config.reranker)
        if reranker is None and config.generation.abstain_threshold is not None:
            raise ValueError(
                "generation.abstain_threshold needs a reranker (reranker.type is none): without "
                "one there are no scores to compare it with; remove it or set a reranker"
            )
        prompt = PromptBuilder(
            create_tokenizer(config.chunker.tokenizer),
            version=config.generation.prompt,
            context_chunks=config.generation.context_chunks,
            context_max_tokens=config.generation.context_max_tokens,
            max_chunks_per_doc=config.generation.max_chunks_per_doc,
        )
        settings = PipelineConfig(
            candidates=config.retrieval.candidates,
            context_chunks=config.generation.context_chunks,
            max_answer_tokens=config.generation.max_answer_tokens,
            abstain_threshold=config.generation.abstain_threshold,
            verify_policy=config.verifier.policy,
        )
        client = llm if llm is not None else build_llm(config.llm)
        verifier = build_verifier(config.verifier, client)
        store: SessionStore | None = None
        condenser: QuestionCondenser | None = None
        talk = config.conversation
        if talk.enabled:
            from ragkit.conversation.condense import LLMCondenser
            from ragkit.conversation.sessions import SQLiteSessionStore

            if sessions:
                store = SQLiteSessionStore(talk.path, ttl_s=talk.ttl_s, keep_turns=talk.keep_turns)
            condenser = LLMCondenser(
                client,
                when=talk.condense_when,
                prompt=talk.condense_prompt,
                history_turns=talk.history_turns,
                max_tokens=talk.condense_max_tokens,
            )
        return cls(
            CollectionRetriever(config),
            prompt,
            client,
            settings,
            reranker=reranker,
            verifier=verifier,
            tracer=tracer,
            sessions=store,
            condenser=condenser,
            history_turns=talk.history_turns,
            answer_turns=talk.answer_turns,
        )

    async def aclose(self) -> None:
        """Close the connections of the LLM client and the retriever, if they hold any."""
        for part in (self.llm, self.retriever):
            close = getattr(part, "aclose", None)
            if close is not None:
                await close()

    async def answer(
        self,
        query: Query,
        *,
        session_id: str | None = None,
        user_id: str = "anonymous",
        history: Sequence[Turn] | None = None,
    ) -> Answer:
        """Answer ``query``. With ``session_id`` the session's earlier turns are read and this turn
        is stored (another user's session raises ``SessionAccessError``); ``history`` gives earlier
        turns directly, for a benchmark, and stores nothing. Without either the question stands
        alone."""
        if session_id is not None and history is not None:
            raise ValueError("give a session_id or a history, not both")
        if not query.text.strip():
            raise ValueError("the question is empty")
        turns: Sequence[Turn] = history if history is not None else ()
        if session_id is not None:
            if self.sessions is None:
                raise ValueError("conversations are switched off (conversation.enabled)")
            turns = await self.sessions.history(session_id, user_id, self.history_turns)
        answer = await self._answer(query, turns)
        if session_id is not None and self.sessions is not None:
            cited = tuple(c.chunk_id for c in answer.citations)
            await self.sessions.append(session_id, user_id, Turn(query.text, answer.text, cited))
        return answer

    async def _answer(self, query: Query, history: Sequence[Turn]) -> Answer:
        trace = self.tracer.trace()
        standalone, extra = "", {}
        question = query
        if history and self.condenser is not None:
            with trace.span("condense"):
                condensed = await self.condenser.condense(history, query.text)
            extra = _condense_usage(condensed)
            if not condensed.skipped and condensed.text != query.text:
                standalone = condensed.text
                question = replace(query, text=standalone)
        with trace.span("retrieve"):
            ranked = await self.retriever.retrieve(question, self.config.candidates)
        top_score: float | None = None
        if self.reranker is not None and ranked:
            # With a cap per document the prompt may pass over some of the best chunks, so the
            # whole ranking is kept for it to choose from; without one it uses only the first few.
            keep = len(ranked) if self.prompt.max_chunks_per_doc else self.config.context_chunks
            with trace.span("rerank"):
                ranked = await self.reranker.rerank(question.text, ranked, top_n=keep)
            if ranked:
                top_score = ranked[0].score
        if not ranked:
            return _not_found(trace, extra, standalone)
        threshold = self.config.abstain_threshold
        if threshold is not None and top_score is not None and top_score < threshold:
            return _not_found(trace, extra, standalone, top_score=top_score)

        shown = list(history)[-self.answer_turns :] if self.answer_turns > 0 else []
        prompt = self.prompt.build(query.text, ranked, shown)
        with trace.span("generate"):
            completion = await self.llm.complete(
                prompt.messages,
                max_tokens=self.config.max_answer_tokens,
                temperature=self.config.temperature,
            )
        text = completion.text.strip()
        if not text:
            raise ValueError(
                f"the LLM sent an empty reply (finish reason: {completion.finish_reason!r})"
            )
        usage = {**_usage(completion), **extra}
        parsed = parse_answer(text, len(prompt.sources))
        context = [source.chunk for source in prompt.sources]
        if parsed.not_found:
            return _not_found(trace, usage, standalone, context, top_score)
        if completion.finish_reason == "length":
            usage["truncated"] = 1
            _log.warning("the answer was cut off at generation.max_answer_tokens")
        if parsed.invalid:
            usage["invalid_citations"] = len(parsed.invalid)
            _log.warning(
                "the answer cites sources it was not given: %s (it had %d)",
                list(parsed.invalid),
                len(prompt.sources),
            )
        given = {n: source.chunk for n, source in enumerate(prompt.sources, start=1)}
        verification = None
        if self.verifier is not None:
            checked = await self._check(trace, prompt.messages, text, parsed, given, usage)
            text, parsed, verification = checked
            # no supported claim, or the model gave up when asked again
            if not any(supported for _, _, supported in verification.sentences):
                return _not_found(trace, usage, standalone, context, top_score, verification)
        citations: Sequence[Citation] = [_citation(n, given[n]) for n in parsed.cited]
        if verification is not None:
            citations = _supported(citations, verification)
        return Answer(
            status="answered",
            text=text,
            citations=citations,
            verification=verification,
            timings_ms=trace.timings_ms(),
            usage=usage,
            trace_id=trace.trace_id,
            standalone_question=standalone,
            top_score=top_score,
            context=context,
        )

    async def _check(
        self,
        trace: Trace,
        messages: Sequence[Message],
        text: str,
        parsed: ParsedAnswer,
        given: Mapping[int, Chunk],
        usage: dict[str, float],
    ) -> tuple[str, ParsedAnswer, Verification]:
        """Verify ``text`` and apply the policy. Returns the answer to give, what it cites and its
        verification (no sentences if the model gave up when asked again). The tokens of the checks
        (``verify_*``) and of a second answer are added to ``usage``."""
        assert self.verifier is not None
        with trace.span("verify"):
            verification = await self.verifier.verify(text, given)
        _add_usage(usage, verification.usage, "verify_")
        unsupported = [s for s, _, supported in verification.sentences if not supported]
        policy = self.config.verify_policy
        if not unsupported or policy == "flag":
            return text, parsed, verification
        if policy == "remove":
            kept = tuple(item for item in verification.sentences if item[2])
            shorter = " ".join(sentence for sentence, _, _ in kept)
            changed = Verification(kept, initial=verification.sentences)
            return shorter, parse_answer(shorter, len(given)), changed
        feedback = _FEEDBACK.format(sentences="\n".join(f"- {s}" for s in unsupported))
        with trace.span("regenerate"):
            completion = await self.llm.complete(
                [*messages, Message("assistant", text), Message("user", feedback)],
                max_tokens=self.config.max_answer_tokens,
                temperature=self.config.temperature,
            )
        _add_usage(usage, _usage(completion))
        second = completion.text.strip()
        if not second:
            raise ValueError(
                f"the LLM sent an empty reply (finish reason: {completion.finish_reason!r})"
            )
        again = parse_answer(second, len(given))
        if again.not_found:
            return second, again, Verification((), initial=verification.sentences)
        with trace.span("verify_again"):
            rechecked = await self.verifier.verify(second, given)
        _add_usage(usage, rechecked.usage, "verify_")
        return second, again, replace(rechecked, initial=verification.sentences)
