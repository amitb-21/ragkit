"""Bootstrap intervals and Cohen's kappa (design 13.3, 13.4)."""

from __future__ import annotations

import numpy as np
import pytest

from eval.stats import bootstrap_ci, cohens_kappa, paired_bootstrap


def test_the_interval_surrounds_the_mean_and_is_reproducible() -> None:
    values = np.random.default_rng(1).normal(5.0, 2.0, size=200)
    result = bootstrap_ci(values)
    assert result.mean == pytest.approx(float(values.mean()))
    assert result.low < result.mean < result.high
    assert result.n == 200
    assert bootstrap_ci(values) == result
    assert bootstrap_ci(values, seed=1) != result
    # close to the textbook interval mean +- 1.96 standard errors
    half = 1.96 * values.std(ddof=1) / np.sqrt(200)
    assert (result.high - result.low) / 2 == pytest.approx(half, rel=0.1)


def test_a_constant_sample_has_a_zero_width_interval() -> None:
    result = bootstrap_ci([0.5] * 20)
    assert (result.mean, result.low, result.high) == (0.5, 0.5, 0.5)


def test_a_95_percent_interval_contains_the_true_mean_about_95_percent_of_the_time() -> None:
    rng = np.random.default_rng(0)
    true_mean = 0.3
    hits = 0
    for trial in range(1000):
        sample = rng.normal(true_mean, 1.0, size=100)
        result = bootstrap_ci(sample, iters=1000, seed=trial)
        hits += result.low <= true_mean <= result.high
    assert 0.92 <= hits / 1000 <= 0.97


def test_paired_bootstrap_of_identical_scores_is_exactly_zero() -> None:
    a = np.random.default_rng(2).random(150)
    assert paired_bootstrap(a, a.copy()) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_matches_the_design_formula() -> None:
    rng = np.random.default_rng(3)
    a = rng.random(300)
    b = a + rng.normal(0.05, 0.1, size=300)
    # the code in design 13.4, written out
    idx = np.random.default_rng(0).integers(0, 300, size=(10_000, 300))
    diffs = (b[idx] - a[idx]).mean(axis=1)
    expected = (
        float((b - a).mean()),
        float(np.percentile(diffs, 2.5)),
        float(np.percentile(diffs, 97.5)),
    )
    assert paired_bootstrap(a, b) == pytest.approx(expected, abs=1e-12)
    mean, low, high = paired_bootstrap(a, b)
    assert 0 < low < mean < high  # a real improvement: the interval excludes zero


def test_resampling_in_blocks_gives_the_same_result(monkeypatch: pytest.MonkeyPatch) -> None:
    values = np.random.default_rng(4).random(777)
    whole = bootstrap_ci(values, iters=3000)
    monkeypatch.setattr("eval.stats._MAX_DRAWS", 5000)  # about six resamples at a time
    assert bootstrap_ci(values, iters=3000) == whole


def test_pairing_beats_comparing_two_separate_intervals() -> None:
    rng = np.random.default_rng(5)
    a = rng.random(100)
    b = a + 0.02 + rng.normal(0, 0.01, size=100)
    assert bootstrap_ci(a).high > bootstrap_ci(b).low  # the two intervals overlap
    assert paired_bootstrap(a, b)[1] > 0  # yet the paired difference is clearly positive


@pytest.mark.parametrize(
    ("values", "match"),
    [([], "empty"), ([1.0, float("nan")], "finite"), ([[1.0, 2.0]], "one-dimensional")],
)
def test_bootstrap_refuses_unusable_scores(values: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bootstrap_ci(values)


def test_bootstrap_refuses_bad_settings_and_unpaired_scores() -> None:
    with pytest.raises(ValueError, match="iters"):
        bootstrap_ci([1.0], iters=0)
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci([1.0], level=1.5)
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap(np.ones(3), np.ones(4))


def pairs(table: list[list[int]]) -> tuple[list[int], list[int]]:
    """Two raters' labels from a confusion table (rows: rater A, columns: rater B)."""
    a: list[int] = []
    b: list[int] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            a += [i] * count
            b += [j] * count
    return a, b


def test_kappa_on_the_textbook_example() -> None:
    # 50 proposals: both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    # p_o = 35/50 = 0.7, p_e = 0.5*0.6 + 0.5*0.4 = 0.5, kappa = 0.4
    a, b = pairs([[20, 5], [10, 15]])
    assert cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_with_three_categories() -> None:
    # judge scores 0-2: p_o = 0.75; marginals A (.3,.5,.2), B (.4,.4,.2) -> p_e = 0.36
    a, b = pairs([[25, 5, 0], [10, 35, 5], [5, 0, 15]])
    assert len(a) == 100
    rows = (0.30, 0.50, 0.20)
    columns = (0.40, 0.40, 0.20)
    p_e = sum(r * c for r, c in zip(rows, columns, strict=True))
    assert cohens_kappa(a, b) == pytest.approx((0.75 - p_e) / (1 - p_e))


def test_kappa_extremes() -> None:
    assert cohens_kappa(["x", "y", "x"], ["x", "y", "x"]) == 1.0
    assert cohens_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == 0.0
    assert cohens_kappa([0, 1], [1, 0]) == -1.0


def test_kappa_refuses_what_it_cannot_measure() -> None:
    with pytest.raises(ValueError, match="same length"):
        cohens_kappa([1], [1, 2])
    with pytest.raises(ValueError, match="empty"):
        cohens_kappa([], [])
    with pytest.raises(ValueError, match="undefined"):
        cohens_kappa([1, 1, 1], [1, 1, 1])
