"""The question-answering pipeline (design 6.4): retrieve, optionally rerank, build the prompt,
generate, read the citations and optionally verify them. Usable without any service::

    pipeline = RAGPipeline.from_config(load_config("rag.yaml"))
    answer = await pipeline.answer(Query("How do I ...?", "docs"))

The abstention threshold on reranker scores comes with step 4.2; until then the pipeline abstains
when nothing is retrieved or the model replies ``NOT_FOUND``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ragkit import registry
from ragkit.config import AppConfig
from ragkit.generate.citations import parse_answer
from ragkit.generate.context import PromptBuilder, source_title
from ragkit.generate.llm.base import MeteredCompletion
from ragkit.models import Answer, Chunk, Citation, Completion, Query
from ragkit.obs.tracing import Trace, Tracer
from ragkit.ports import CitationVerifier, LLMClient, Reranker, Retriever
from ragkit.tokenize import create_tokenizer

_log = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "Not found in the documents."


@dataclass(frozen=True)
class PipelineConfig:
    candidates: int = 40  # chunks asked of the retriever
    context_chunks: int = 5  # chunks the reranker keeps
    max_answer_tokens: int = 500
    temperature: float = 0.0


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


def _not_found(trace: Trace, usage: Mapping[str, float] | None = None) -> Answer:
    return Answer(
        status="not_found",
        text=NOT_FOUND_ANSWER,
        timings_ms=trace.timings_ms(),
        usage=usage or {},
        trace_id=trace.trace_id,
    )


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
    ) -> None:
        self.retriever = retriever
        self.prompt = prompt
        self.llm = llm
        self.config = config
        self.reranker = reranker
        self.verifier = verifier
        self.tracer = tracer or Tracer()

    @classmethod
    def from_config(
        cls, config: AppConfig, *, llm: LLMClient | None = None, tracer: Tracer | None = None
    ) -> RAGPipeline:
        """The pipeline a configuration describes. ``llm`` replaces the configured client."""
        # The composition root: the only place here that knows how adapters are built.
        from ragkit.generate.llm.factory import build_llm
        from ragkit.retrieve.factory import CollectionRetriever

        reranker: Reranker | None = None
        if config.reranker.type != "none":
            reranker = registry.create("reranker", config.reranker.model_dump())
        verifier: CitationVerifier | None = None
        if config.verifier.type != "none":
            verifier = registry.create("verifier", config.verifier.model_dump())
        prompt = PromptBuilder(
            create_tokenizer(config.chunker.tokenizer),
            version=config.generation.prompt,
            context_chunks=config.generation.context_chunks,
            context_max_tokens=config.generation.context_max_tokens,
        )
        settings = PipelineConfig(
            candidates=config.retrieval.candidates,
            context_chunks=config.generation.context_chunks,
            max_answer_tokens=config.generation.max_answer_tokens,
        )
        return cls(
            CollectionRetriever(config),
            prompt,
            llm if llm is not None else build_llm(config.llm),
            settings,
            reranker=reranker,
            verifier=verifier,
            tracer=tracer,
        )

    async def aclose(self) -> None:
        """Close the LLM client's connections, if it holds any."""
        close = getattr(self.llm, "aclose", None)
        if close is not None:
            await close()

    async def answer(self, query: Query) -> Answer:
        if not query.text.strip():
            raise ValueError("the question is empty")
        trace = self.tracer.trace()
        with trace.span("retrieve"):
            ranked = await self.retriever.retrieve(query, self.config.candidates)
        if self.reranker is not None and ranked:
            with trace.span("rerank"):
                ranked = await self.reranker.rerank(
                    query.text, ranked, top_n=self.config.context_chunks
                )
        if not ranked:
            return _not_found(trace)

        prompt = self.prompt.build(query.text, ranked)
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
        usage = _usage(completion)
        parsed = parse_answer(text, len(prompt.sources))
        if parsed.not_found:
            return _not_found(trace, usage)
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
        citations: Sequence[Citation] = [_citation(n, given[n]) for n in parsed.cited]
        verification = None
        if self.verifier is not None:
            with trace.span("verify"):
                verification = await self.verifier.verify(text, given)
        return Answer(
            status="answered",
            text=text,
            citations=citations,
            verification=verification,
            timings_ms=trace.timings_ms(),
            usage=usage,
            trace_id=trace.trace_id,
        )
