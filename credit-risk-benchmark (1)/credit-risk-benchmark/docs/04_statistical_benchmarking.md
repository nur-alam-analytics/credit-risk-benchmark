# 04 — Statistical Benchmarking (The Actual Point of This Project)

**Concepts used here:** repeated stratified k-fold cross-validation, paired
vs. unpaired significance tests, the Shapiro-Wilk normality check, the
paired t-test, the Wilcoxon signed-rank test, Cohen's d, confidence
intervals on a difference of means.
**Source file:** `src/benchmark.py`

## The Problem With "Just Compare the Accuracy Numbers"

Here's what almost every ML portfolio project does: train five models,
run each once on a single train/test split, rank them by accuracy, declare
a winner. Here's the problem — a single split is one random draw. Run it
again with a different `random_state` and the ranking can change, purely
from chance, especially when two models are genuinely close in quality.

This project instead asks the more honest question: **"Is Model A actually
better than Model B, or could this difference just be noise?"** — and
answers it the same way you'd evaluate an A/B test (see the Python Mastery
Handbook's Appendix D2 case study; the statistical machinery is identical).

## Step 1 — Repeated Stratified K-Fold, Not a Single Split

```python
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1", n_jobs=-1)
```

This produces **25 F1 scores per model** (5 folds × 5 repeats with
different random splits), not one. That distribution of scores is what
makes a real statistical test possible — a single number has no notion of
"uncertainty" to test.

**Stratified** matters specifically because our target is imbalanced
(71.8%/28.2%). A plain `KFold` could, by bad luck, put a disproportionate
share of the minority "bad" class into one fold — `StratifiedKFold`
guarantees every fold keeps roughly the same class ratio as the full
dataset.

## Step 2 — Comparing Two Models: Paired, Not Independent

```python
diffs = a - b   # per-fold score differences
```

Both models were evaluated on the **exact same folds** (same
`random_state`), so we can compute the score difference fold-by-fold and
test whether THAT set of differences is meaningfully different from zero.
This is a **paired** test — it removes fold-to-fold difficulty variance
from the comparison entirely (some folds are just harder than others for
every model), which makes it a more powerful, more correct test than
comparing two independent, unpaired sets of scores.

## Step 3 — Choosing the Right Test: t-test vs. Wilcoxon

```python
_, normality_p = stats.shapiro(diffs)
if normality_p > 0.05:
    t_stat, p_value = stats.ttest_rel(a, b)
    test_used = "paired t-test"
else:
    _, p_value = stats.wilcoxon(a, b)
    test_used = "Wilcoxon signed-rank test"
```

The paired t-test assumes the differences are approximately normally
distributed. We don't just assume that — we check it first with a
Shapiro-Wilk test, and fall back to the Wilcoxon signed-rank test (a
non-parametric alternative that doesn't require that assumption) if the
check fails. This exact decision tree is described in the ML Math
Handbook's hypothesis-testing chapter — this file is that theory, applied.

## Step 4 — Effect Size: Cohen's d

```python
cohens_d = diffs.mean() / diffs.std(ddof=1)
```

A p-value only tells you whether a difference is likely real. It says
nothing about whether it's *large*. Cohen's d expresses the difference in
standardized units — roughly, 0.2 = small, 0.5 = medium, 0.8 = large. Our
actual SVM-vs-LogisticRegression result (see the README's results table)
has d≈0.52 — a real, medium-sized, but not enormous, edge. Reporting this
alongside the p-value is what separates "statistically significant" from
"actually matters" (ML Math Handbook, Chapter 15).

## Step 5 — Confidence Interval on the Difference

```python
sem_diff = diffs.std(ddof=1) / np.sqrt(n)
ci = stats.t.interval(0.95, df=n - 1, loc=diffs.mean(), scale=sem_diff)
```

The p-value answers "is there a difference?" The confidence interval
answers "how big might that difference plausibly be?" — a CI of
`[0.001, 0.012]` (our actual SVM-vs-LogReg result) tells you the true
advantage is probably small, even though it's real. A CI that includes
zero (like our actual SVM-vs-XGBoost result) is the numeric signature of
"not significant" — consistent with, but more informative than, just
reporting p > 0.05.

## The Honest, Non-Cherry-Picked Result

Run `python -m src.benchmark` yourself and you'll see: SVM beats Logistic
Regression significantly, but **SVM vs. XGBoost is NOT significant**
(p=0.053 — just over the conventional 0.05 threshold). A less rigorous
project would report "SVM is the best model" as an unqualified fact. This
one reports the more honest, more useful conclusion: SVM and XGBoost are
statistically indistinguishable on this dataset, and the choice between
them should probably be made on other grounds (inference speed,
interpretability, deployment constraints) rather than a marginal accuracy
difference that might not even be real.

## Try It Yourself

```bash
python -m src.benchmark   # runs the full statistical comparison, prints every step
pytest tests/test_benchmark.py -v   # tests the statistical logic itself against synthetic data with a KNOWN correct answer
```
