# 08 — Testing Strategy and CI

**Concepts used here:** data validation tests, model regression tests, API
tests, testing statistical logic against synthetic ground truth, CI
pipelines.
**Source files:** `tests/`, `.github/workflows/ci.yml`

## Four Different KINDS of Tests, On Purpose

This project's 36 tests aren't one undifferentiated pile — they check four
genuinely different things, and conflating them is a common mistake:

### 1. Data validation tests (`test_data_loader.py`)

Check that the RAW DATA matches the schema the rest of the pipeline
assumes — missing columns, unexpected target values, empty files. These
would catch a broken upstream data export before it reaches training at
all.

### 2. Leakage-prevention tests (`test_preprocessing.py`)

The highest-stakes tests in the project.
`test_imputation_statistics_come_only_from_training_fold` doesn't just
check that the code runs — it deliberately corrupts held-out data with an
extreme, obvious value and PROVES the fitted preprocessor never saw it.
This is testing a *property* of the code (leakage cannot occur), not just
a specific input/output pair.

### 3. Statistical-logic tests (`test_benchmark.py`)

This is a subtle but important idea: **we don't test the statistical
comparison logic against our real, noisy ML results** — we test it against
**synthetic data with a known correct answer**.

```python
scores_a = 0.90 + rng.normal(0, 0.01, 30)   # obviously, consistently better
scores_b = 0.70 + rng.normal(0, 0.01, 30)
comparison = compare_models(result_a, result_b)
assert comparison.significant is True
```

If this test used real model scores, a bug in the significance-testing
code could hide behind "well, ML results are noisy, who knows." Using
synthetic data where we KNOW model A is better lets the test assert a
specific, unambiguous, correct answer — this is how you test statistics
code without fooling yourself.

### 4. Model regression tests (`test_model_quality.py`)

```python
MINIMUM_ACCEPTABLE_F1 = 0.55
assert scores.mean() > MINIMUM_ACCEPTABLE_F1
```

These assert a **documented minimum bar**, not a specific target score —
deliberately, so they don't need updating every time the benchmark numbers
shift slightly after a small change. Their job is to catch a *silent
regression* (a feature-engineering bug, a dependency upgrade that changes
a default hyperparameter) — not to enforce a specific number.

### 5. API tests (`test_api.py`)

Test the serving CONTRACT — status codes, response shape, input validation
— independent of whether the underlying model is highly accurate. A model
could have mediocre F1 and still have a perfectly correct, well-tested
API; these are orthogonal concerns and the test suite treats them that
way.

## Why `pytest.ini` Has a `slow` Marker

```ini
markers =
    slow: marks tests that fit full models
```

Model-quality regression tests (`test_model_quality.py`) actually fit
models — they're slower than everything else in the suite. Marking them
lets CI (or a developer, locally) choose fast feedback
(`pytest -m "not slow"`) versus full confidence (`pytest`), rather than
forcing every single run to pay the full cost.

## The CI Pipeline

```yaml
- name: Run fast test suite (...)
  run: pytest tests/ -v -m "not slow"
- name: Run full test suite including model-quality regression tests
  run: pytest tests/ -v
```

Every push and pull request runs the complete suite automatically — a
contributor (or future you) gets an immediate, objective signal about
whether a change broke something, rather than finding out days later.

## Try It Yourself

```bash
pytest tests/ -v                    # everything, 36 tests
pytest tests/ -v -m "not slow"       # skip the model-fitting tests, fast feedback
pytest tests/test_preprocessing.py -v   # just the leakage-prevention tests
pytest tests/ --cov=src              # with a coverage report, if pytest-cov is installed
```
