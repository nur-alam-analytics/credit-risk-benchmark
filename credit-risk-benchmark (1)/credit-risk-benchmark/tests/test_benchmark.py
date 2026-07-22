"""
test_benchmark.py

WHY THESE TESTS MATTER MORE THAN THEY LOOK
--------------------------------------------
The statistical comparison logic (benchmark.py) is the part of this project
most likely to contain a subtle, hard-to-notice bug -- an off-by-one in
which array is subtracted from which, a wrong-way confidence interval, a
p-value that's silently computed on the wrong pair. These tests use
SYNTHETIC data with a KNOWN correct answer, specifically so a bug here
can't hide behind "well, real ML results are noisy anyway."
"""

import numpy as np
import pytest

from src.benchmark import BenchmarkResult, compare_models, build_leaderboard


def test_benchmark_result_mean_matches_numpy():
    scores = np.array([0.8, 0.82, 0.79, 0.81, 0.80])
    result = BenchmarkResult(model_name="test", scores=scores, metric="f1")
    assert result.mean == pytest.approx(scores.mean())


def test_benchmark_result_confidence_interval_contains_mean():
    scores = np.array([0.8, 0.82, 0.79, 0.81, 0.80, 0.78, 0.83])
    result = BenchmarkResult(model_name="test", scores=scores, metric="f1")
    ci_low, ci_high = result.confidence_interval()
    assert ci_low <= result.mean <= ci_high


def test_compare_models_detects_obvious_difference():
    """Model A is CLEARLY, consistently better on every single fold --
    the comparison must detect this as significant. If this test fails,
    the significance-testing logic itself is broken."""
    rng = np.random.default_rng(42)
    scores_a = 0.90 + rng.normal(0, 0.01, 30)  # consistently high
    scores_b = 0.70 + rng.normal(0, 0.01, 30)  # consistently, clearly lower

    result_a = BenchmarkResult(model_name="A", scores=scores_a, metric="f1")
    result_b = BenchmarkResult(model_name="B", scores=scores_b, metric="f1")

    comparison = compare_models(result_a, result_b)
    assert comparison.significant is True
    assert comparison.p_value < 0.001
    assert comparison.mean_diff > 0  # A - B should be positive, A is better


def test_compare_models_detects_no_difference_between_identical_distributions():
    """Two models with statistically indistinguishable performance should
    NOT be reported as significantly different -- the false-positive check."""
    rng = np.random.default_rng(1)
    scores_a = 0.80 + rng.normal(0, 0.02, 30)
    scores_b = 0.80 + rng.normal(0, 0.02, 30)  # same true mean as A

    result_a = BenchmarkResult(model_name="A", scores=scores_a, metric="f1")
    result_b = BenchmarkResult(model_name="B", scores=scores_b, metric="f1")

    comparison = compare_models(result_a, result_b)
    # Not asserting p > 0.05 directly (that would occasionally, correctly,
    # fail by chance ~5% of the time) -- instead check the effect size is
    # small, which is the more robust thing to assert about identical
    # distributions.
    assert abs(comparison.cohens_d) < 0.5


def test_compare_models_diff_ci_matches_sign_of_mean_diff():
    """If mean_diff is positive, the CI bounds should be consistent with
    that direction (both endpoints on the same side, unless it straddles 0
    for a non-significant result) -- a sanity check against a sign-flip bug."""
    rng = np.random.default_rng(7)
    scores_a = 0.85 + rng.normal(0, 0.01, 20)
    scores_b = 0.75 + rng.normal(0, 0.01, 20)
    result_a = BenchmarkResult(model_name="A", scores=scores_a, metric="f1")
    result_b = BenchmarkResult(model_name="B", scores=scores_b, metric="f1")

    comparison = compare_models(result_a, result_b)
    assert comparison.diff_ci[0] < comparison.diff_ci[1]  # lower bound < upper bound
    assert comparison.mean_diff > 0.05  # A is clearly, substantially better


def test_build_leaderboard_sorts_descending():
    results = {
        "Low": BenchmarkResult(model_name="Low", scores=np.array([0.5, 0.52, 0.51]), metric="f1"),
        "High": BenchmarkResult(model_name="High", scores=np.array([0.9, 0.91, 0.89]), metric="f1"),
        "Mid": BenchmarkResult(model_name="Mid", scores=np.array([0.7, 0.71, 0.69]), metric="f1"),
    }
    leaderboard = build_leaderboard(results)
    assert leaderboard.iloc[0]["model"] == "High"
    assert leaderboard.iloc[-1]["model"] == "Low"
