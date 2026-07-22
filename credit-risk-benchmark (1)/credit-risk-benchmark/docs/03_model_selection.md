# 03 — Model Selection: Why These Six Families

**Concepts used here:** the Factory design pattern, class imbalance
handling, bias-variance tradeoffs between model families.
**Source file:** `src/models.py`

## Why a Factory Function Instead of Just Writing Six Scripts

```python
def get_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    models = { "LogisticRegression": ..., "RandomForest": ..., ... }
    pipelines = {name: Pipeline([...]) for name, model in models.items()}
    return pipelines
```

This is the **Factory pattern** (see the Python Mastery Handbook, Appendix
B1). Every other module in this project — `benchmark.py`, `train.py`,
`evaluate.py`, even the test suite — asks this ONE function for "every
model I should compare," rather than each independently hardcoding a list
of sklearn classes. Adding a 7th model family means adding one entry here.
Without this pattern, you'd need to remember to update the training
script, the benchmark script, AND the test fixtures every time — and
they'd inevitably drift out of sync.

## Why These Six Model Families, Specifically

We deliberately picked models that represent genuinely different
*inductive biases*, not six variations on the same idea:

| Model | Why it's here |
| --- | --- |
| **Logistic Regression** | The interpretable baseline — coefficients have a direct, explainable meaning. Any other model needs to beat this by enough to justify losing that interpretability. |
| **Random Forest** | An ensemble of high-variance trees, averaged down. Handles nonlinear feature interactions with minimal tuning. |
| **XGBoost** | Gradient-boosted trees — usually the strongest performer on structured/tabular data in practice, at the cost of more hyperparameters. |
| **SVM** | A fundamentally different mechanism (maximum-margin separation) — worth including specifically BECAUSE it doesn't share Random Forest/XGBoost's tree-based assumptions. |
| **KNN** | A simple, non-parametric baseline with no training phase at all — useful as a sanity check on how much the other models are actually learning versus just being complex. |
| **Neural Net (MLPClassifier)** | Included to demonstrate that "more complex" isn't automatically "better" on a dataset this size — see the actual benchmark results, where it underperforms simpler models. |

That last row matters: **the honest result of this benchmark is that the
neural net does NOT win.** A weaker portfolio project would either omit an
underperforming model or quietly not mention it. This one reports it,
because an accurate negative result is more credible — and more
interesting — than a curated list of only-flattering ones.

## Handling Class Imbalance

Our target is 71.8% "good" / 28.2% "bad" — imbalanced enough to matter, not
extreme enough to need synthetic oversampling (SMOTE). We handle it with
each model's native class-weighting mechanism instead:

```python
LogisticRegression(..., class_weight="balanced", ...)
RandomForestClassifier(..., class_weight="balanced", ...)
xgb.XGBClassifier(..., scale_pos_weight=3200 / 1254, ...)
```

`class_weight="balanced"` tells sklearn to weight each class inversely
proportional to its frequency — the minority class ("bad") contributes
more to the loss per example, correcting the model's natural tendency to
just predict the majority class most of the time. XGBoost doesn't have a
`class_weight` parameter, so `scale_pos_weight` (ratio of negative to
positive examples) achieves the same effect through its own API — this is
exactly the kind of small, model-specific detail that's easy to get wrong
if you don't read each library's docs carefully rather than assuming a
uniform interface.

## Try It Yourself

```bash
python -m src.models   # fits all 6 pipelines, prints a quick sanity-check accuracy for each
```

Note that `python -m src.models` reports **training accuracy**, not
cross-validated performance — that's intentional; it's a fast smoke test
("did every pipeline fit without crashing?"), not a real evaluation. The
real, statistically rigorous evaluation lives in `benchmark.py`, covered
next.
