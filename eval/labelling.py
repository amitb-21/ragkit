"""Human labels for validating the judge (plan step 4.4): a sample of answers, a form a person
fills in, and the agreement between their labels and the judge's.

The form and the items behind it hold dataset text (questions, article passages), so they live in
``data/`` and are never committed. What is committed, in ``eval/labels/``, is the labels with the
IDs of the questions and the system's own answers.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from eval.judge import JudgeError, LLMJudge
from eval.stats import cohens_kappa
from ragkit.generate.citations import cited_numbers
from ragkit.generate.context import source_title
from ragkit.generate.llm.base import LLMError
from ragkit.generate.verify import split_sentences
from ragkit.models import Answer, Chunk, Grades

NULL_TYPE = "null_query"
MAX_ABSTAINED = 4  # scored by rule: nothing to validate, a few are enough


@dataclass(frozen=True)
class LabelItem:
    key: str  # L01, ... : what the form calls it
    question_id: str
    run_id: str
    type: str
    question: str
    gold: str
    answerable: bool
    status: str
    answer: str
    sentences: tuple[tuple[str, tuple[int, ...]], ...] = ()  # to label for support
    sources: tuple[
        tuple[int, str, str], ...
    ] = ()  # (number, title, text): all the answer was given


@dataclass(frozen=True)
class Label:
    correctness: int | None
    sentences: tuple[bool | None, ...]

    @property
    def empty(self) -> bool:
        return self.correctness is None and all(s is None for s in self.sentences)


# --- sampling -------------------------------------------------------------------------------------


def _order(*parts: str) -> str:
    """A fixed pseudo-random order that does not depend on how the lines came in."""
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _spread(lines: Sequence[Mapping[str, Any]], n: int) -> list[Mapping[str, Any]]:
    """``n`` lines taken in turns from every (type, right or wrong) group."""
    groups: dict[tuple[str, float], list[Mapping[str, Any]]] = {}
    for line in sorted(lines, key=lambda x: _order(x["id"])):
        key = (line["type"], line["metrics"].get("accuracy", 0.0))
        groups.setdefault(key, []).append(line)
    chosen: list[Mapping[str, Any]] = []
    queues = [groups[key] for key in sorted(groups)]
    while len(chosen) < n and any(queues):
        for queue in queues:
            if queue and len(chosen) < n:
                chosen.append(queue.pop(0))
    return chosen


def _item(
    run_id: str, line: Mapping[str, Any], chunks: Mapping[str, Chunk], *, with_sources: bool
) -> LabelItem:
    sentences: tuple[tuple[str, tuple[int, ...]], ...] = ()
    sources: tuple[tuple[int, str, str], ...] = ()
    if with_sources:
        given = {c["n"]: chunks[c["chunk_id"]] for c in line["context"]}
        sources = tuple((n, source_title(c), c.text) for n, c in sorted(given.items()))
        sentences = tuple(
            (text, tuple(n for n in cited_numbers(text) if n in given))
            for text in split_sentences(line["answer"])
        )
    return LabelItem(
        key="",
        question_id=line["id"],
        run_id=run_id,
        type=line["type"],
        question=line["question"],
        gold=line["gold"],
        answerable=line["type"] != NULL_TYPE,
        status=line["status"],
        answer=line["answer"],
        sentences=sentences,
        sources=sources,
    )


def sample_items(
    short: tuple[str, Sequence[Mapping[str, Any]]],
    long: tuple[str, Sequence[Mapping[str, Any]]],
    chunks: Mapping[str, Chunk],
    *,
    n_short: int,
    n_long: int,
) -> list[LabelItem]:
    """``n_long`` full-sentence answers (labelled for correctness and support) and ``n_short``
    others (correctness only), mixed over question types and outcomes, in a fixed mixed order."""
    long_id, long_lines = long
    usable = [x for x in long_lines if not x["error"] and x["status"] == "answered"]
    picked_long = _spread(usable, n_long)
    taken = {line["id"] for line in picked_long}
    short_id, short_lines = short
    others = [x for x in short_lines if not x["error"] and x["id"] not in taken]
    abstained = _spread(
        [x for x in others if x["status"] == "not_found"], min(MAX_ABSTAINED, n_short // 6)
    )
    answered = _spread([x for x in others if x["status"] == "answered"], n_short - len(abstained))
    items = [_item(long_id, x, chunks, with_sources=True) for x in picked_long]
    items += [_item(short_id, x, chunks, with_sources=False) for x in abstained + answered]
    items.sort(key=lambda item: _order(item.question_id, item.run_id))
    return [replace(item, key=f"L{i:02d}") for i, item in enumerate(items, start=1)]


def write_items(path: Path, items: Sequence[LabelItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(asdict(item), ensure_ascii=False) + "\n" for item in items)
    path.write_text(text, encoding="utf-8", newline="\n")


def read_items(path: Path) -> list[LabelItem]:
    if not path.is_file():
        raise ValueError(f"no items file {path.as_posix()}")
    items = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        data = json.loads(line)
        data["sentences"] = tuple((text, tuple(numbers)) for text, numbers in data["sentences"])
        data["sources"] = tuple(tuple(source) for source in data["sources"])
        items.append(LabelItem(**data))
    return items


# --- the form -------------------------------------------------------------------------------------

INSTRUCTIONS = """\
# Labelling form

Fill in every line that starts with `>>>`, after the colon. Change nothing else. You can stop and
come back: empty fields are simply not counted yet. Judge only from what is on this page, not from
what you know yourself, and do not look at the run outputs while labelling.

**`>>> correctness:`** how good the system's answer is, compared with the reference answer.
- `2` it states the same facts as the reference (wording may differ; extra citations do not matter)
- `1` partly correct, or incomplete
- `0` wrong; or it answers although the reference says the question cannot be answered; or it
  says it cannot answer although the reference has an answer
- If the system gives no answer and the reference says it cannot be answered, that is `2`.

**`>>> s1:`, `>>> s2:`, ...** (only some items) whether the sources support that sentence of the
system's answer. This is not about whether it matches the reference.
- `y` the sources listed for the sentence, taken together, state or clearly imply all of it
- `n` any part of it is missing from them, contradicted, or a guess
- A bare name or yes/no is the answer to the question: `y` if the sources show it is that answer.
- A "sentence" that is only citation marks, such as `[1]`, claims nothing: `n`.
- "sources: all" means the sentence cites nothing; judge it against all the sources shown.
"""

_HEADER = re.compile(r"^## (L\d+)\s*$")
_FIELD = re.compile(r"^>>> (correctness|s\d+):(.*)$")


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _quoted(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines())


def render_form(items: Sequence[LabelItem]) -> str:
    parts = [INSTRUCTIONS]
    for item in items:
        answer = (
            "(no answer: the system said it could not find it)"
            if item.status == "not_found"
            else item.answer
        )
        block = [
            f"## {item.key}",
            "",
            f"**Question:** {_one_line(item.question)}",
            "",
            f"**Reference answer:** {_one_line(item.gold)}"
            + ("" if item.answerable else " (the question cannot be answered from the documents)"),
            "",
            "**System answer:**",
            _quoted(answer),
            "",
            ">>> correctness: ",
        ]
        for i, (sentence, numbers) in enumerate(item.sentences, start=1):
            listed = ", ".join(map(str, numbers)) or "all"
            block += ["", f"Sentence {i} (sources: {listed}):", _quoted(sentence), f">>> s{i}: "]
        if item.sources:
            needed: set[int] = set()
            for _, numbers in item.sentences:
                needed |= set(numbers) or {n for n, _, _ in item.sources}
            block += ["", "**Sources:**"]
            for n, title, text in item.sources:
                if n in needed:
                    block += ["", f"**[{n}]** {_one_line(title)}", _quoted(text)]
        parts.append("\n".join(block) + "\n")
    return "\n---\n\n".join(parts)


def _fields(text: str) -> list[tuple[int, str, str, str]]:
    """Every field line as (line index, item key, field name, value)."""
    found = []
    key = ""
    for index, line in enumerate(text.split("\n")):
        if header := _HEADER.match(line):
            key = header[1]
        elif key and (field := _FIELD.match(line)):
            found.append((index, key, field[1], field[2].strip()))
    return found


def parse_form(text: str, items: Sequence[LabelItem]) -> dict[str, Label]:
    values: dict[tuple[str, str], str] = {
        (key, name): value for _, key, name, value in _fields(text.replace("\r\n", "\n"))
    }
    labels: dict[str, Label] = {}
    for item in items:
        score = values.get((item.key, "correctness"), "")
        if score not in ("", "0", "1", "2"):
            raise ValueError(f"{item.key}: correctness must be 0, 1 or 2, got {score!r}")
        support: list[bool | None] = []
        for i in range(1, len(item.sentences) + 1):
            value = values.get((item.key, f"s{i}"), "").lower()
            if value not in ("", "y", "n"):
                raise ValueError(f"{item.key}: s{i} must be y or n, got {value!r}")
            support.append(None if not value else value == "y")
        labels[item.key] = Label(int(score) if score else None, tuple(support))
    return labels


def set_label(text: str, key: str, field: str, value: str) -> str:
    """The form with one field filled in."""
    lines = text.split("\n")
    for index, found_key, name, _ in _fields(text.replace("\r\n", "\n")):
        if (found_key, name) == (key, field):
            end = "\r" if lines[index].endswith("\r") else ""
            lines[index] = f">>> {field}: {value}{end}"
            return "\n".join(lines)
    raise ValueError(f"the form has no field {field} in item {key}")


# --- agreement ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Kappa:
    n: int
    observed: float  # share of items labelled the same
    kappa: float | None  # None: undefined (both raters used one and the same single label)
    low: float | None  # 95% bootstrap interval over items
    high: float | None
    table: Mapping[tuple[int, int], int]  # (human, judge) -> how many


@dataclass(frozen=True)
class Agreement:
    correctness: Kappa | None
    faithfulness: Kappa | None  # over sentences
    rule_graded: int  # abstentions, left out
    failed: int  # items the judge gave no grade for


def _kappa(pairs: Sequence[tuple[int, int]], iters: int = 2000, seed: int = 0) -> Kappa | None:
    if not pairs:
        return None

    def of(chosen: Sequence[tuple[int, int]]) -> float | None:
        try:
            return cohens_kappa([a for a, _ in chosen], [b for _, b in chosen])
        except ValueError:
            return None

    value = of(pairs)
    low = high = None
    if value is not None:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(pairs), size=(iters, len(pairs)))
        found = [k for row in draws if (k := of([pairs[i] for i in row])) is not None]
        if found:
            low, high = (float(x) for x in np.percentile(found, [2.5, 97.5]))
    table: dict[tuple[int, int], int] = {}
    for pair in pairs:
        table[pair] = table.get(pair, 0) + 1
    same = sum(a == b for a, b in pairs) / len(pairs)
    return Kappa(len(pairs), same, value, low, high, table)


def as_answer(item: LabelItem) -> Answer:
    context = tuple(
        Chunk(
            chunk_id=f"{item.key}-{n}",
            doc_id=title,
            text=text,
            embed_text=f"{title}\n\n{text}",
            heading_path=(),
            start=0,
            end=len(text),
            metadata={},
        )
        for n, title, text in item.sources
    )
    status: Any = item.status
    return Answer(status, item.answer, context=context)


@dataclass(frozen=True)
class Failure:
    """An item the judge gave no grade for, with what asking still used."""

    message: str
    usage: Mapping[str, float]


async def grade_items(
    items: Sequence[LabelItem],
    labels: Mapping[str, Label],
    judge: LLMJudge,
    *,
    concurrency: int = 4,
) -> dict[str, Grades | Failure]:
    """The judge's grades of every labelled item, or why one could not be graded."""
    gate = asyncio.Semaphore(concurrency)

    async def one(item: LabelItem) -> tuple[str, Grades | Failure]:
        async with gate:
            try:
                return item.key, await judge.grade(_Question(item), as_answer(item))
            except JudgeError as error:
                return item.key, Failure(str(error), error.usage)
            except LLMError as error:
                return item.key, Failure(str(error), {})

    wanted = [item for item in items if not labels[item.key].empty]
    return dict(await asyncio.gather(*(one(item) for item in wanted)))


@dataclass(frozen=True)
class _Question:
    item: LabelItem

    @property
    def question(self) -> str:
        return self.item.question

    @property
    def answer(self) -> str:
        return self.item.gold

    @property
    def answerable(self) -> bool:
        return self.item.answerable


def agreement(
    items: Sequence[LabelItem],
    labels: Mapping[str, Label],
    grades: Mapping[str, Grades | Failure],
) -> Agreement:
    scores: list[tuple[int, int]] = []
    support: list[tuple[int, int]] = []
    rule_graded = failed = 0
    for item in items:
        grade = grades.get(item.key)
        if grade is None:
            continue
        if isinstance(grade, Failure):
            failed += 1
            continue
        label = labels[item.key]
        if grade.rule_graded:
            rule_graded += 1
            continue
        if label.correctness is not None:
            scores.append((label.correctness, grade.correctness))
        for mine, (_, _, theirs) in zip(label.sentences, grade.sentences, strict=False):
            if mine is not None:
                support.append((int(mine), int(theirs)))
    return Agreement(_kappa(scores), _kappa(support), rule_graded, failed)
