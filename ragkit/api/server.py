"""The HTTP service (design 17): ``uvicorn ragkit.api.server:app``.

It reads ``RAGKIT_CONFIG`` (a YAML file; default settings if unset), ``.env`` and the environment,
like the command line. Retrieval and answering are those of :class:`ragkit.pipeline.RAGPipeline`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Path, Request, Response
from fastapi import Query as QueryParam
from fastapi.responses import JSONResponse

from ragkit.api.deps import Ready, ServerState, get_state
from ragkit.api.schemas import (
    SESSION_PATTERN,
    USER_PATTERN,
    AskRequest,
    AskResponse,
    AskSessionResponse,
    CitationBody,
    Health,
    Readiness,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from ragkit.config import AppConfig, load_runtime_config
from ragkit.conversation.sessions import SessionAccessError
from ragkit.generate.llm.base import LLMError
from ragkit.generate.verify import VerificationError
from ragkit.models import Query
from ragkit.pipeline import RAGPipeline

_log = logging.getLogger(__name__)


def create_app(*, config: AppConfig | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    """With no ``pipeline`` the service builds its own at start-up from ``config`` (default: the
    runtime configuration) and closes it at shutdown; a ``pipeline`` passed in stays its owner's."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = config or load_runtime_config(os.environ.get("RAGKIT_CONFIG") or None)
        owned = pipeline is None
        built = pipeline if pipeline is not None else RAGPipeline.from_config(settings)
        state = ServerState(built, settings.collection)
        app.state.server = state
        state.warming = asyncio.create_task(state.warm())  # loads in the background
        try:
            yield
        finally:
            state.warming.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await state.warming
            if owned:
                await built.aclose()

    api = FastAPI(title="ragkit", version="0.1.0", lifespan=lifespan)

    @api.get("/healthz", response_model=Health)
    async def healthz() -> Health:
        """The process is alive."""
        return Health(status="ok")

    @api.get("/readyz", response_model=Readiness)
    async def readyz(request: Request) -> JSONResponse:
        """Ready once the stores and the embedder are loaded, and while the store answers; 503
        otherwise."""
        state = get_state(request)
        if state.ready:
            if not await state.reachable():
                gone = Readiness(status="unreachable", detail="the store does not answer")
                return JSONResponse(gone.model_dump(), status_code=503)
            return JSONResponse(Readiness(status="ready").model_dump(exclude_none=True))
        failed = state.failure is not None
        body = Readiness(status="failed" if failed else "loading", detail=state.failure)
        return JSONResponse(body.model_dump(exclude_none=True), status_code=503)

    @api.post("/v1/search", response_model=SearchResponse)
    async def search(body: SearchRequest, state: Ready) -> SearchResponse:
        """Retrieval only: the best chunks with their scores."""
        query = Query(
            body.question,
            body.collection or state.default_collection,
            body.filter.to_filter() if body.filter else None,
        )
        started = time.perf_counter()
        found = await state.pipeline.retriever.retrieve(query, body.k)
        elapsed = (time.perf_counter() - started) * 1000
        return SearchResponse(
            results=[
                SearchHit(
                    chunk_id=hit.chunk.chunk_id,
                    doc_id=hit.chunk.doc_id,
                    text=hit.chunk.text,
                    score=hit.score,
                    source=hit.source,
                    heading_path=list(hit.chunk.heading_path),
                    start=hit.chunk.start,
                    end=hit.chunk.end,
                )
                for hit in found
            ],
            timings_ms={"retrieve": elapsed},
        )

    @api.post("/v1/ask", response_model=AskSessionResponse | AskResponse)
    async def ask(body: AskRequest, state: Ready) -> AskResponse:
        """An answer with citations, or ``not_found``. With ``session_id`` it continues that
        conversation."""
        if body.stream:
            raise HTTPException(status_code=501, detail="streaming answers arrive in step 6.1")
        query = Query(
            body.question,
            body.collection or state.default_collection,
            body.filter.to_filter() if body.filter else None,
        )
        if body.session_id is not None and state.pipeline.sessions is None:
            raise HTTPException(status_code=400, detail="conversations are switched off")
        try:
            answer = await state.pipeline.answer(
                query, session_id=body.session_id, user_id=body.user_id
            )
        except SessionAccessError as error:
            raise HTTPException(
                status_code=403, detail="that session belongs to another user"
            ) from error
        except VerificationError as error:
            _log.error("the answer could not be verified: %s", error)
            raise HTTPException(
                status_code=502, detail="the answer could not be verified"
            ) from error
        except LLMError as error:
            _log.error("the LLM request failed: %s", error)  # the provider's words stay in the log
            raise HTTPException(
                status_code=502, detail="the language model request failed"
            ) from error
        fields: dict[str, Any] = {
            "answer": answer.text,
            "status": answer.status,
            "citations": [
                CitationBody(
                    n=c.n,
                    doc_id=c.doc_id,
                    title=c.title,
                    section=c.section,
                    start=c.start,
                    end=c.end,
                    supported=c.supported,
                )
                for c in answer.citations
            ],
            "timings_ms": dict(answer.timings_ms),
            "usage": dict(answer.usage),
            "trace_id": answer.trace_id,
        }
        if body.session_id is None:
            return AskResponse(**fields)
        return AskSessionResponse(
            **fields,
            session_id=body.session_id,
            standalone_question=answer.standalone_question or None,
        )

    @api.delete("/v1/sessions/{session_id}", status_code=204)
    async def forget(
        session_id: Annotated[str, Path(pattern=SESSION_PATTERN)],
        state: Ready,
        user_id: Annotated[str, QueryParam(pattern=USER_PATTERN)] = "anonymous",
    ) -> Response:
        """Forget a conversation. Deleting one that does not exist is not an error."""
        if state.pipeline.sessions is None:
            raise HTTPException(status_code=400, detail="conversations are switched off")
        try:
            await state.pipeline.sessions.delete(session_id, user_id)
        except SessionAccessError as error:
            raise HTTPException(
                status_code=403, detail="that session belongs to another user"
            ) from error
        return Response(status_code=204)

    return api


app = create_app()
