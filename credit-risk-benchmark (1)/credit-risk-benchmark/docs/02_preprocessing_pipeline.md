# 02 — The Preprocessing Pipeline (and Why It's the Most Important File Here)

**Concepts used here:** data leakage, `ColumnTransformer`, median vs. mean
imputation, feature scaling requirements by model family.
**Source file:** `src/preprocessing.py`

## Why This File Gets Extra Attention

If every other file in this repo had a bug, the damage would be "the model
is worse than it could be." If this file has a bug, the damage is
different in kind: **the benchmark numbers themselves become untrustworthy**,
because a leaked statistic can make a bad model look artificially good in
cross-validation, and that illusion won't show up until production. This
is the single most consequential correctness property in the whole
project — see the Python Mastery Handbook's Appendix D1 case study for a
real story of exactly this failure mode.

## The Core Idea: fit() Learns, transform() Applies

```python
numeric_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
```

`SimpleImputer(strategy="median")` doesn't know the median until you call
`.fit()` on some data. Whatever data you fit it on is the ONLY data whose
statistics it will ever use — call `.transform()` on completely different
data afterward, and it applies the SAME median, never recomputing.

This is exactly why we wrap everything in a `Pipeline`/`ColumnTransformer`
instead of manually imputing before splitting data: `cross_val_score` and
`RepeatedStratifiedKFold` (used in `benchmark.py`) automatically call
`.fit()` only on each fold's training portion internally. Leakage becomes
**structurally impossible** rather than something we have to remember to
avoid every time we write a new script.

## Why Median, Not Mean, for Imputation

```python
df["Income"].describe()
# mean    141.69
# 75%     170.00
# max     959.00
```

Income is heavily right-skewed (a handful of high earners pull the mean
up). Imputing missing values with the mean would systematically insert
values that are too high relative to most applicants' real income. The
median is robust to that skew — this is the same mean-vs-median judgment
call covered in the ML Math Handbook's descriptive statistics chapter,
applied to a real imputation decision instead of a summary statistic.

## Why Some Models Need Scaling and Others Don't

```python
("scale", StandardScaler()),
```

`StandardScaler` transforms every numeric feature to mean=0, std=1. This
matters enormously for:

- **Logistic Regression, SVM, Neural Net** — all use gradient-based
  optimization or distance calculations; a feature measured in the
  thousands (Income) would dominate a feature measured in single digits
  (Seniority) purely due to scale, not actual predictive power.
- **Random Forest, XGBoost** — tree-based models split on thresholds
  independently per feature; scaling changes nothing about which splits
  they choose. Scaling here is harmless, just unnecessary.

We scale for everyone anyway, for simplicity and because it costs nothing
for the tree-based models — but understanding WHY it's optional for them
(and not for the others) is exactly the kind of question that comes up in
an ML interview.

## Handling Unknown Categories Without Crashing

```python
("encode", OneHotEncoder(handle_unknown="ignore")),
```

In production (`serve.py`), a request might include a `Job` value the
training data never saw. Without `handle_unknown="ignore"`, that single
unexpected category would crash the entire API request with an unhandled
exception. With it, the unknown category simply encodes to all-zeros
across every known category's one-hot column — a graceful degradation
instead of a 500 error. `tests/test_api.py::test_predict_handles_unseen_category_gracefully`
verifies this directly.

## Try It Yourself

```bash
python -m src.preprocessing   # fits the ColumnTransformer, prints shape before/after
pytest tests/test_preprocessing.py -v   # includes a test that PROVES no leakage occurs
```

Read `tests/test_preprocessing.py::test_imputation_statistics_come_only_from_training_fold`
closely — it deliberately corrupts held-out data with an extreme value and
confirms the fitted imputer never saw it. That's not a hypothetical
concern; it's the exact failure this file exists to prevent.
