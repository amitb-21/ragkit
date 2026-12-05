"""The formats every benchmark adapter and run shares (design 13.1 and 13.5)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass

Split = Literal["dev", "test", "all"]


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class EvidenceSpan:
    """Gold evidence: a character span of a document, or (with no offsets) the whole document.

    Offsets are half-open, into ``Document.text``, so labels survive re-chunking. ``relevance`` is
    the benchmark's grade for document-level judgments; spans are graded by overlap instead.
    """

    doc_id: str = Field(min_length=1)
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)
    relevance: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _span_is_whole_and_not_empty(self) -> EvidenceSpan:
        if (self.start is None) != (self.end is None):
            raise ValueError("give both start and end, or neither (document-level evidence)")
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError(f"empty evidence span: start {self.start}, end {self.end}")
        return self


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvalItem(_Model):
    """One benchmark question in the shared format."""

    id: str = Field(min_length=1)
    benchmark: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = ""  # empty for retrieval-only benchmarks
    evidence: tuple[EvidenceSpan, ...] = ()
    answerable: bool = True
    tags: tuple[str, ...] = ()  # the benchmark's own categories
    split: Literal["dev", "test"]


class MetricSummary(_Model):
    """A mean over questions with its 95% bootstrap interval."""

    mean: float
    low: float
    high: float
    n: int = Field(gt=0)


class RunRecord(_Model):
    """One row of ``results/runs.jsonl``. No field has a default: a row cannot omit one."""

    run_id: str = Field(min_length=1)
    timestamp: str  # ISO 8601
    benchmark: str
    split: Split
    config_name: str  # the experiment's config file, to tell rows apart at a glance
    config_hash: str
    git_commit: str
    index_version: str
    model_ids: dict[str, str]  # role ("embedder", "llm", ...) -> model ID
    n_questions: int = Field(ge=0)
    metrics: dict[str, MetricSummary]
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
