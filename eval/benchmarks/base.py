"""What every benchmark adapter provides, and the frozen dev/test splits (design 15.2, 15.3).

Most benchmarks have no development split, so a fixed share of their questions is ``dev`` (all
tuning) and the rest is ``test``. The ID lists are committed in ``eval/splits/`` and are the
source of truth: once a file exists it is only read, never regenerated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, model_validator

from eval.schema import EvalItem
from ragkit.models import Answer, Document

DEV_FRACTION = 0.3
SEED = 0


@runtime_checkable
class BenchmarkAdapter(Protocol):
    name: str

    def documents(self) -> Iterable[Document]: ...  # the corpus as standard Documents

    def items(self, split: str) -> Iterable[EvalItem]: ...  # "dev", "test" or "all"

    def score(self, item: EvalItem, answer: Answer) -> dict[str, float]: ...  # official scorer


class SplitFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark: str
    seed: int
    dev_fraction: float
    source: dict[str, str]  # where the queries came from, including the dataset revision
    dev: tuple[str, ...]
    test: tuple[str, ...]

    @model_validator(mode="after")
    def _parts_are_disjoint(self) -> SplitFile:
        everything = [*self.dev, *self.test]
        if len(set(everything)) != len(everything):
            raise ValueError("a query ID is listed twice, or in both dev and test")
        return self


def make_split(
    ids: Iterable[str], *, dev_fraction: float = DEV_FRACTION, seed: int = SEED
) -> tuple[list[str], list[str]]:
    """``(dev, test)``, both sorted. Queries are ordered by SHA-256 of ``"seed:id"`` and the first
    ``dev_fraction`` of them (rounded) are dev, so the result depends on nothing but the IDs and the
    seed: not on their order, the platform or a library's random generator."""
    unique = set(ids)
    ordered = sorted(unique, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    n_dev = int(len(ordered) * dev_fraction + 0.5)
    return sorted(ordered[:n_dev]), sorted(ordered[n_dev:])


def make_stratified_split(groups: Mapping[str, str]) -> tuple[list[str], list[str]]:
    """``(dev, test)`` with the split of :func:`make_split` made inside every group, so each group
    (a question type, say) has the same share in both parts. ``groups`` maps ID to group."""
    members: dict[str, list[str]] = {}
    for item, group in groups.items():
        members.setdefault(group, []).append(item)
    dev: list[str] = []
    test: list[str] = []
    for ids in members.values():
        part_dev, part_test = make_split(ids)
        dev += part_dev
        test += part_test
    return sorted(dev), sorted(test)


def sample_ids(ids: Iterable[str], n: int) -> list[str]:
    """``n`` of the IDs, chosen by SHA-256 of ``"limit:id"``: the same whatever the order of
    ``ids``, spread over their kinds as chance spreads them, and a larger ``n`` extends a smaller
    one. Used for ``--limit``, so a first small run is part of a later bigger one."""
    if n < 0:
        raise ValueError(f"a sample size cannot be negative, got {n}")
    ordered = sorted(set(ids), key=lambda i: hashlib.sha256(f"limit:{i}".encode()).hexdigest())
    return ordered[:n]


def load_split(path: str | Path) -> SplitFile:
    return SplitFile.model_validate_json(Path(path).read_text(encoding="utf-8"))


def freeze_split(
    path: str | Path,
    benchmark: str,
    ids: Iterable[str],
    *,
    source: Mapping[str, str],
    groups: Mapping[str, str] | None = None,
) -> tuple[SplitFile, bool]:
    """The split in ``path``, creating it if the file does not exist; returns it and whether it was
    created. An existing file that does not fit the data is an error. With ``groups`` (ID to
    group) a new split is stratified by group."""
    target = Path(path)
    wanted = set(ids)
    if target.is_file():
        frozen = load_split(target)
        if frozen.source != dict(source):
            raise ValueError(
                f"{target} was frozen from another source revision ({frozen.source}) than this "
                f"data ({dict(source)}); it is not regenerated automatically"
            )
        listed = {*frozen.dev, *frozen.test}
        if listed != wanted:
            raise ValueError(
                f"{target} lists {len(listed)} queries but the data has {len(wanted)} "
                f"({len(wanted - listed)} new, {len(listed - wanted)} gone); a frozen split is not "
                "regenerated automatically"
            )
        return frozen, False
    dev, test = make_stratified_split(groups) if groups is not None else make_split(wanted)
    split = SplitFile(
        benchmark=benchmark,
        seed=SEED,
        dev_fraction=DEV_FRACTION,
        source=dict(source),
        dev=tuple(dev),
        test=tuple(test),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(split.model_dump(mode="json"), indent=1) + "\n"
    target.write_text(text, encoding="utf-8", newline="\n")
    return split, True
