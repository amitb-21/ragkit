"""Uncertainty and agreement: bootstrap intervals and Cohen's kappa (design 13.3 and 13.4)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from eval.schema import MetricSummary

_MAX_DRAWS = 2_000_000  # indices held in memory at once (FiQA has thousands of questions)


def _scores(values: ArrayLike) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"scores must be one-dimensional, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("scores are empty")
    if not np.isfinite(array).all():
        raise ValueError("scores must be finite")
    return array


def _resampled_means(values: np.ndarray, iters: int, seed: int) -> np.ndarray:
    """The means of ``iters`` resamples with replacement. Drawn in blocks to bound memory; the
    generator yields the same indices however they are split."""
    if iters <= 0:
        raise ValueError(f"iters must be positive, got {iters}")
    rng = np.random.default_rng(seed)
    n = len(values)
    block = max(1, _MAX_DRAWS // n)
    means = np.empty(iters)
    for first in range(0, iters, block):
        rows = min(block, iters - first)
        means[first : first + rows] = values[rng.integers(0, n, size=(rows, n))].mean(axis=1)
    return means


def bootstrap_ci(
    values: ArrayLike, iters: int = 10_000, seed: int = 0, level: float = 0.95
) -> MetricSummary:
    """The mean of per-question scores with a percentile bootstrap interval over questions."""
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    scores = _scores(values)
    means = _resampled_means(scores, iters, seed)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return MetricSummary(mean=float(scores.mean()), low=float(low), high=float(high), n=len(scores))


def paired_bootstrap(
    a: ArrayLike, b: ArrayLike, iters: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of ``b - a`` with a 95% interval; ``a`` and ``b`` are per-question scores in the same
    order. An interval that contains zero means the difference is not significant."""
    first, second = _scores(a), _scores(b)
    if first.shape != second.shape:
        raise ValueError(f"paired scores need the same length, got {len(first)} and {len(second)}")
    # Resampling the per-question differences is resampling a and b with the same indices.
    result = bootstrap_ci(second - first, iters=iters, seed=seed)
    return result.mean, result.low, result.high


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement of two raters beyond chance: ``(p_o - p_e) / (1 - p_e)``, unweighted."""
    if len(a) != len(b):
        raise ValueError(f"the two raters need the same length, got {len(a)} and {len(b)}")
    if not a:
        raise ValueError("labels are empty")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True))
    first, second = Counter(a), Counter(b)
    chance = sum(count * second[label] for label, count in first.items())  # in units of 1/n^2
    if chance == n * n:
        raise ValueError(
            "kappa is undefined when both raters give every item the same single label"
        )
    return (observed * n - chance) / (n * n - chance)
