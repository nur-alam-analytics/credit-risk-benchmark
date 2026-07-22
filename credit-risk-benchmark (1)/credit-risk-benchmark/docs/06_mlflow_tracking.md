# 06 — Experiment Tracking with MLflow

**Concepts used here:** experiment tracking, reproducibility, model
registry basics.
**Source file:** `src/train.py`

## The Problem This Solves

Three weeks from now: "which hyperparameters gave us that 0.643 F1 score
again? Was that with 5 repeats or 10? Did we compare it against XGBoost's
tuned or default settings?" Without tracking, this is genuinely
unanswerable — the answer lived in a terminal scrollback that's long gone.

## What We Log, and Why

```python
with mlflow.start_run(run_name=name):
    mlflow.log_param("model_family", name)
    mlflow.log_param("cv_n_splits", args.n_splits)
    mlflow.log_param("cv_n_repeats", args.n_repeats)
    mlflow.log_metric(f"mean_{args.metric}", result.mean)
    mlflow.log_metric(f"std_{args.metric}", result.std)
    mlflow.log_metric("ci_95_low", ci_low)
    mlflow.log_metric("ci_95_high", ci_high)
```

Every model in the benchmark gets logged as its own MLflow run —
parameters (what configuration produced this result) alongside metrics
(what score it got), so every run is independently filterable and
comparable in the MLflow UI later. The **confidence interval bounds are
logged as metrics too**, not just the mean — so even browsing the UI, you
can see the uncertainty around each number, not just a misleadingly
precise-looking point estimate.

The winning model additionally gets its full serialized pipeline logged as
an artifact:

```python
mlflow.sklearn.log_model(winner_pipeline, name="model", serialization_format="pickle")
```

## A Real Bug We Hit Building This (Left In Deliberately)

While building this project, `mlflow.sklearn.log_model()` initially failed
with an `UntrustedTypesFoundException` — MLflow 3.x defaults to a newer,
stricter `skops` serialization format that rejected a `numpy.dtype` object
buried inside our sklearn `Pipeline`. The fix was explicit:
`serialization_format="pickle"`, with a comment explaining the tradeoff
(pickle executes arbitrary code on load, which matters if you're loading
someone else's untrusted model file — not a concern here, since we only
ever load models we ourselves produced).

This is worth knowing about specifically because **library defaults change
between versions**, and "the tutorial I followed used a different MLflow
version" is one of the most common real sources of a confusing error you
have to diagnose yourself.

## Viewing Results

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# then open http://127.0.0.1:5000
```

(In Docker: `docker compose up mlflow-ui`, then the same URL.)

## Try It Yourself

```bash
python -m src.train --n-splits 5 --n-repeats 5
```

Run it twice with different `--n-repeats` values, then open the MLflow UI
and compare the two sets of runs side by side — this is the entire point:
answering "did changing this setting actually change the result?" without
relying on memory.
