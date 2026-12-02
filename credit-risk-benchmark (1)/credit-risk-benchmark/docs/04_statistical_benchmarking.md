# 04 — Statistical Benchmarking: What Repeated CV Can and Cannot Establish

**Concepts used here:** repeated stratified k-fold cross-validation, paired
fold comparisons, dependence between resamples, effect sizes, uncertainty,
multiple comparisons, and external validation.
**Source file:** `src/benchmark.py`

## Why Repeated Cross-Validation Helps

A single train/test split can produce a ranking that depends heavily on one
random partition. Repeated stratified cross-validation gives a broader
descriptive view of how model scores vary across different partitions.

```python
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1", n_jobs=-1)
```

With five folds and five repeats, each model produces 25 fold scores.
Stratification keeps the class proportions broadly similar across folds,
which matters because the target is imbalanced (approximately 71.8% good
and 28.2% bad).

## Why the Existing Paired Tests Need Caution

The models use the same folds, so pairing their scores is sensible as a
way to compare like-with-like. However, **the 25 paired differences are
not 25 independent observations**:

- Within a repeat, training sets overlap substantially.
- Across repeats, the same applicants appear in many training and
  validation partitions.
- A model trained on one fold therefore shares much of its training data
  with models trained on other folds.

The current implementation applies an ordinary paired t-test (or a
Wilcoxon signed-rank fallback) to those 25 fold differences and calculates
a conventional t confidence interval as if the differences were
independent. The normality check does not solve the dependence problem:
Wilcoxon also relies on independent paired observations.

As a result, the saved p-values and confidence intervals can understate
uncertainty. They are **exploratory summaries only**, not confirmatory
significance tests. The four pairwise comparisons in the saved report are
also unadjusted for multiple testing.

## How to Read the Saved Results

The saved leaderboard is useful for describing model performance in this
specific resampling exercise:

- SVM has the highest mean F1 (0.6425).
- Logistic Regression (0.6358) and XGBoost (0.6351) are close to SVM.
- Random Forest (0.6184), MLP (0.5789) and KNN (0.4492) have lower mean
  F1 in the saved run.

Do not translate the old p-values into statements such as "SVM is
statistically better" or "SVM and XGBoost are statistically tied." The
defensible statement is that SVM had the highest observed mean F1 in this
benchmark, with XGBoost and Logistic Regression close behind.

## What Would Support Stronger Claims?

1. **Use a dependence-aware comparison.** A corrected resampled
   significance procedure can account approximately for overlap between
   training and test partitions. Its assumptions and limitations should be
   stated; it is not a substitute for independent data.
2. **Control the comparison family.** If several models are compared,
   adjust inferential p-values (for example, with Holm's procedure) rather
   than interpreting each unadjusted test at 0.05.
3. **Separate selection from final evaluation.** Use nested CV or reserve an
   untouched test set. Choose the model and any hyperparameters using only
   development data, then evaluate the final selection once.
4. **Validate externally.** Evaluate on a later or otherwise independent
   sample that reflects the intended applicant population and operating
   conditions.

Until those steps are completed, the leaderboard is a useful model
comparison exercise, not evidence that one model is ready for lending
decisions.

## Try It Yourself

```bash
python -m src.benchmark
pytest tests/test_benchmark.py -v
```

The current benchmark script reproduces the saved fold-wise summaries.
Its inferential outputs should be treated as exploratory until the
dependence-aware and multiple-comparison improvements above are implemented
and independently validated.
