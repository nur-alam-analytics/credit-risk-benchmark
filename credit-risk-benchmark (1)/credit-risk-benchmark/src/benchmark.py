"""
benchmark.py

WHY THIS MODULE EXISTS
-----------------------
This is the actual differentiator of this project. Most portfolio projects
compare models by looking at one accuracy/F1 number per model and picking
the highest one. That is not a statistically sound comparison -- a single
train/test split can make one model look better than another purely by
chance (Python Mastery Handbook, Appendix D2 makes the same point about
A/B tests; the exact same logic applies to comparing models).

Instead, this module:
  1. Runs REPEATED STRATIFIED K-FOLD cross-validation for every model, so
     each model produces a DISTRIBUTION of scores (one per fold), not a
     single point estimate.
  2. Runs a PAIRED significance test (paired t-test, with a Wilcoxon
     signed-rank fallback for when normality is doubtful) between the top
     two models' per-fold scores, because the same folds were used for
     both models -- a paired test is more powerful and correct than an
     unpaired one here (ML Math Handbook, Chapter 13).
  3. Reports Cohen's d (effect size) and a 95% confidence interval on the
     score DIFFERENCE -- not just a p-value -- so "statistically
     significant" is never confused with "practically meaningful"
     (ML Math Handbook, Chapter 15).

Concepts used here: RepeatedStratifiedKFold, paired t-test vs. Wilcoxon
signed-rank test, Cohen's d, confidence intervals on a difference of means.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from scipy import stats


@dataclass
class BenchmarkResult:
    """Holds the full distribution of CV scores for one model, not just its mean."""
    model_name: str
    scores: np.ndarray
    metric: str

    @property
    def mean(self) -> float:
        return float(self.scores.mean())

    @property
    def std(self) -> float:
        return float(self.scores.std(ddof=1))

    def confidence_interval(self, confidence: float = 0.95) -> tuple[float, float]:
        """95% CI on the mean score itself (Chapter 12, ML Math Handbook)."""
        n = len(self.scores)
        sem = self.scores.std(ddof=1) / np.sqrt(n)
        return stats.t.interval(confidence, df=n - 1, loc=self.scores.mean(), scale=sem)


@dataclass
class PairwiseComparison:
    """The result of comparing two models' per-fold scores statistically."""
    model_a: str
    model_b: str
    mean_diff: float
    p_value: float
    test_used: str
    cohens_d: float
    diff_ci: tuple[float, float]
    significant: bool = field(init=False)

    def __post_init__(self):
        self.significant = self.p_value < 0.05


def run_benchmark(
    pipelines: dict, X, y, metric: str = "f1", n_splits: int = 5, n_repeats: int = 5,
    random_state: int = 42
) -> dict[str, BenchmarkResult]:
    """Run repeated stratified k-fold CV for every model in `pipelines`.

    n_splits=5, n_repeats=5 gives 25 fold-scores per model -- enough for a
    meaningful paired significance test without excessive runtime. Stratified
    is essential here because our target is imbalanced (~72/28); a plain
    KFold could produce folds with wildly different class ratios by chance.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)

    results = {}
    for name, pipeline in pipelines.items():
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring=metric, n_jobs=-1)
        results[name] = BenchmarkResult(model_name=name, scores=scores, metric=metric)
        print(f"{name}: {metric}={scores.mean():.4f} (+/- {scores.std():.4f}) across {len(scores)} folds")

    return results


def compare_models(result_a: BenchmarkResult, result_b: BenchmarkResult) -> PairwiseComparison:
    """Statistically compare two models' CV fold scores.

    Uses a PAIRED test because both models were evaluated on the exact same
    folds (RepeatedStratifiedKFold with the same random_state) -- this
    removes fold-to-fold variance from the comparison and gives a more
    powerful, correct test than comparing two independent samples would.

    We check the normality of the paired differences first (Shapiro-Wilk)
    and fall back to the non-parametric Wilcoxon signed-rank test if the
    normal-distribution assumption behind the paired t-test looks shaky --
    exactly the judgment call described in the ML Math Handbook's
    hypothesis-testing chapter.
    """
    a, b = result_a.scores, result_b.scores
    diffs = a - b

    _, normality_p = stats.shapiro(diffs)
    if normality_p > 0.05:
        t_stat, p_value = stats.ttest_rel(a, b)
        test_used = "paired t-test"
    else:
        _, p_value = stats.wilcoxon(a, b)
        test_used = "Wilcoxon signed-rank test"

    # Cohen's d for PAIRED samples: mean difference / std of the differences.
    cohens_d = diffs.mean() / diffs.std(ddof=1)

    n = len(diffs)
    sem_diff = diffs.std(ddof=1) / np.sqrt(n)
    ci = stats.t.interval(0.95, df=n - 1, loc=diffs.mean(), scale=sem_diff)

    return PairwiseComparison(
        model_a=result_a.model_name,
        model_b=result_b.model_name,
        mean_diff=float(diffs.mean()),
        p_value=float(p_value),
        test_used=test_used,
        cohens_d=float(cohens_d),
        diff_ci=(float(ci[0]), float(ci[1])),
    )


def build_leaderboard(results: dict[str, BenchmarkResult]) -> pd.DataFrame:
    """A clean, sorted summary table -- mean, std, and 95% CI per model."""
    rows = []
    for name, result in results.items():
        ci_low, ci_high = result.confidence_interval()
        rows.append({
            "model": name,
            "mean_" + result.metric: round(result.mean, 4),
            "std": round(result.std, 4),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
        })
    df = pd.DataFrame(rows).sort_values(f"mean_{list(results.values())[0].metric}", ascending=False)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    from src.data_loader import load_raw_data, get_feature_target_split
    from src.features import add_engineered_features
    from src.models import get_model_pipelines

    df = load_raw_data("data/raw/credit_data.csv")
    X, y = get_feature_target_split(df)
    X = add_engineered_features(X)

    pipelines = get_model_pipelines()
    results = run_benchmark(pipelines, X, y, metric="f1", n_splits=5, n_repeats=5)

    print("\n=== Leaderboard ===")
    leaderboard = build_leaderboard(results)
    print(leaderboard.to_string(index=False))

    ranked = leaderboard["model"].tolist()
    top_two = ranked[:2]
    comparison = compare_models(results[top_two[0]], results[top_two[1]])
    print(f"\n=== Statistical comparison: {comparison.model_a} vs {comparison.model_b} ===")
    print(f"Test used: {comparison.test_used}")
    print(f"Mean difference: {comparison.mean_diff:.4f}")
    print(f"p-value: {comparison.p_value:.4f}")
    print(f"Cohen's d: {comparison.cohens_d:.4f}")
    print(f"95% CI on difference: [{comparison.diff_ci[0]:.4f}, {comparison.diff_ci[1]:.4f}]")
    print(f"Statistically significant at alpha=0.05: {comparison.significant}")
