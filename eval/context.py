"""What reached the prompt of an end-to-end run (plan step 4.1b): how many different articles the
model was shown, and whether every gold article was among them. A multi-hop question needs chunks
from several articles; if the context is crowded with chunks of one, the rest cannot be answered.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContextCoverage:
    questions: int  # answerable questions with gold articles whose prompt was built
    mean_distinct_articles: float
    mean_chunks: float
    all_gold_present: float  # share of the questions whose prompt held every gold article
    mean_gold_share: float  # mean share of a question's gold articles that the prompt held


def context_coverage(
    lines: Sequence[Mapping[str, Any]], gold: Mapping[str, set[str]]
) -> ContextCoverage:
    """Over the questions that have gold articles, were answered without error, and reached a
    prompt (a question that retrieved nothing never did)."""
    distinct: list[int] = []
    chunks: list[int] = []
    complete: list[float] = []
    share: list[float] = []
    for line in lines:
        wanted = gold.get(line["id"], set())
        shown = [c["doc_id"] for c in line.get("context", ())]
        if not wanted or not shown or line.get("error"):
            continue
        present = wanted & set(shown)
        distinct.append(len(set(shown)))
        chunks.append(len(shown))
        complete.append(1.0 if present == wanted else 0.0)
        share.append(len(present) / len(wanted))
    if not distinct:
        raise ValueError("no question with gold articles and a recorded context in this run")
    n = len(distinct)
    return ContextCoverage(
        questions=n,
        mean_distinct_articles=sum(distinct) / n,
        mean_chunks=sum(chunks) / n,
        all_gold_present=sum(complete) / n,
        mean_gold_share=sum(share) / n,
    )


def coverage_of_run(
    results_dir: Path, run_id: str, gold: Mapping[str, set[str]]
) -> ContextCoverage:
    path = results_dir / run_id / "outputs.jsonl"
    if not path.is_file():
        raise ValueError(f"no run {run_id!r} with outputs in {results_dir.as_posix()}")
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
    return context_coverage(lines, gold)
