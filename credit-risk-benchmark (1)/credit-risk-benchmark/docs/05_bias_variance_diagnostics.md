# 05 — Bias-Variance Diagnostics via Learning Curves

**Concepts used here:** the bias-variance tradeoff, learning curves,
overfitting vs. underfitting signatures.
**Source file:** `src/evaluate.py`

## Why a Single F1 Score Isn't Enough to Diagnose a Model

Knowing a model's F1 score tells you *how well* it's doing. It tells you
nothing about *why* — whether it's too simple to capture the real pattern
(high bias) or too sensitive to the specific training sample it happened
to see (high variance). A learning curve makes that distinction visible
directly, by plotting training and validation score against increasing
amounts of training data.

## Reading a Learning Curve

```python
train_sizes, train_scores, val_scores = learning_curve(
    pipeline, X, y, cv=cv, scoring=scoring, train_sizes=np.linspace(0.1, 1.0, 8),
)
```

- **Both curves low and close together** → high bias (underfitting). More
  data won't help — the model itself is too constrained to represent the
  true relationship. The fix is a more expressive model or better
  features, not more rows.
- **A large, persistent gap between a high training score and a lower
  validation score** → high variance (overfitting). The model is fitting
  noise specific to the training set. The fix is more data, stronger
  regularization, or a simpler model.
- **Both curves converging to a reasonably high score, close together** →
  a well-fit model for the amount of data available.

## Our Actual, Real Results

Running `python -m src.evaluate` on this project's real data produces:

```
SVM:          final train=0.7025, val=0.6362, gap=0.0663  -> well-fit
RandomForest: final train=0.8761, val=0.6085, gap=0.2676  -> overfitting signature
```

This is a genuinely useful, concrete finding: **Random Forest is
overfitting** on this dataset (a 0.27 gap between training and validation
F1 is large), while **SVM is comfortably well-fit** (a 0.07 gap). This
single diagnostic explains something the leaderboard alone doesn't: even
though Random Forest's cross-validated F1 (0.618) isn't dramatically worse
than SVM's (0.643), its training score suggests it's "memorizing" more of
the training set than it's able to generalize — a signal that tuning
`max_depth` lower, or increasing `min_samples_leaf`, would likely help
more for Random Forest specifically than it would for SVM.

## Why This Matters for a Real Project, Not Just This One

This is exactly the kind of diagnostic that turns "my model scored X" into
"my model scored X, and here's specifically what I'd tune next and why" —
the difference between a portfolio project that shows you can call
`.fit()` and one that shows you understand what's happening when you do.

## Try It Yourself

```bash
python -m src.evaluate
```

This regenerates `results/learning_curve_svm.png` and
`results/learning_curve_rf.png` — open them and look at the shape of the
gap yourself, not just the printed numbers.
