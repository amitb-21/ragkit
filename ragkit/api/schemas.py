"""Request and response bodies of the HTTP service (design 17.1)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ragkit.models import Filter

# No "@": a collection name must not be able to name another version of an index (docs@v2).
CollectionName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
# Until authentication (step 7.1) the caller says who it is; the session store only keeps one
# caller's conversation from being read or extended by another.
SESSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
USER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$"
SessionId = Annotated[str, StringConstraints(pattern=SESSION_PATTERN)]
UserId = Annotated[str, StringConstraints(pattern=USER_PATTERN)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FilterBody(_Body):
    """Chunks must match every ``equals`` entry and, for each ``any_of`` key, one of its values."""

    equals: dict[str, Any] = Field(default_factory=dict)
    any_of: dict[str, list[Any]] = Field(default_factory=dict)

    def to_filter(self) -> Filter:
        return Filter(equals=self.equals, any_of=self.any_of)


class AskRequest(_Body):
    question: Question
    collection: CollectionName | None = Field(default=None, description="Default: the config's.")
    filter: FilterBody | None = None
    stream: bool = Field(default=False, description="Server-sent events: not built yet (6.1).")
    session_id: SessionId | None = Field(
        default=None, description="Continue this conversation; follow-ups are condensed."
    )
    user_id: UserId = Field(
        default="anonymous", description="Owner of the session, until authentication (7.1)."
    )


class SearchRequest(_Body):
    question: Question
    collection: CollectionName | None = Field(default=None, description="Default: the config's.")
    filter: FilterBody | None = None
    k: int = Field(default=10, ge=1, le=200)


class CitationBody(BaseModel):
    n: int
    doc_id: str
    title: str
    section: str
    start: int
    end: int
    supported: bool | None = None  # set by verification (step 4.3)


class AskResponse(BaseModel):
    answer: str
    status: Literal["answered", "not_found"]
    citations: list[CitationBody]
    timings_ms: dict[str, float]
    usage: dict[str, float]
    trace_id: str


class AskSessionResponse(AskResponse):
    """The answer to a question asked inside a session."""

    session_id: str
    standalone_question: str | None = None  # the follow-up as rewritten for retrieval, if it was


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float
    source: str
    heading_path: list[str]
    start: int
    end: int


class SearchResponse(BaseModel):
    results: list[SearchHit]
    timings_ms: dict[str, float]


class Health(BaseModel):
    status: Literal["ok"]


class Readiness(BaseModel):
    status: Literal["ready", "loading", "failed", "unreachable"]
    detail: str | None = None
