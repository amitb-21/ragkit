"""What the endpoints share: the server's state and the check that it is ready."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from ragkit.pipeline import RAGPipeline

_log = logging.getLogger(__name__)
CHECK_TIMEOUT_S = 5.0


@dataclass
class ServerState:
    pipeline: RAGPipeline
    default_collection: str
    ready: bool = False
    failure: str | None = None
    warming: asyncio.Task[None] | None = field(default=None, repr=False)

    async def warm(self) -> None:
        """Load the default collection's stores and embedder; only then is the service ready."""
        try:
            warm = getattr(self.pipeline.retriever, "warm", None)
            if warm is not None:
                await warm(self.default_collection)
            self.ready = True
        except Exception as error:  # the cause goes to /readyz; the process stays up
            _log.exception("loading the stores failed")
            self.failure = f"{type(error).__name__}: {error}"

    async def reachable(self) -> bool:
        """Whether the store still answers (a database can go away after start-up)."""
        check = getattr(self.pipeline.retriever, "check", None)
        if check is None:
            return True
        try:
            await asyncio.wait_for(check(self.default_collection), CHECK_TIMEOUT_S)
        except Exception:  # the cause goes to the log; it may name hosts and users
            _log.warning("the store does not answer", exc_info=True)
            return False
        return True


def get_state(request: Request) -> ServerState:
    state: ServerState = request.app.state.server
    return state


def require_ready(state: Annotated[ServerState, Depends(get_state)]) -> ServerState:
    if not state.ready:
        raise HTTPException(status_code=503, detail="the service is still loading; see /readyz")
    return state


Ready = Annotated[ServerState, Depends(require_ready)]
