# 01 — Data and Feature Engineering

**Concepts used here:** data validation, schema enforcement, ratio features,
domain-driven feature engineering.
**Source files:** `src/data_loader.py`, `src/features.py`

## Why This Piece Exists

Every project starts with "load the data" — but that innocent sentence
hides two very different responsibilities that this project deliberately
keeps separate:

1. **Is this data what I expect it to be?** (`data_loader.py`)
2. **What derived signals should the model actually see?** (`features.py`)

Mixing these together is how projects end up with cleaning logic
duplicated across three notebooks that quietly drift out of sync.

## The Dataset

We use a real credit-scoring dataset (4,454 loan applicants, 13 raw
features, hosted publicly via the [Rdatasets](https://github.com/vincentarelbundock/Rdatasets)
project's `modeldata::credit_data`). The target, `Status`, is `good` or
`bad` — literally "did this applicant turn out to be a credit risk."

We picked this dataset over the more commonly-used synthetic churn/Titanic
data specifically because it's a **real, mixed-type, imperfect** dataset:
it has genuine missing values (Income is missing for 381 applicants, not
because we removed them, but because that's what happened in the real
data-collection process), a realistic class imbalance (71.8% good / 28.2%
bad — not artificially balanced), and a mix of numeric and categorical
columns that forces real preprocessing decisions.

## `data_loader.py` — Validate Before You Trust

```python
EXPECTED_COLUMNS = {
    "Status", "Seniority", "Home", "Time", "Age", "Marital", "Records",
    "Job", "Expenses", "Income", "Assets", "Debt", "Amount", "Price",
}
```

This isn't defensive-programming paranoia for its own sake. If tomorrow's
data export renames a column, or the target starts including a third
category, we want that to fail LOUDLY, on the very first line of the
pipeline — not silently, three modules later, as a confusing shape
mismatch inside a model's `.fit()` call.

```python
y = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
```

Notice `POSITIVE_CLASS = "bad"`. This single line decides what "positive"
means for every metric downstream — precision, recall, F1 are all with
respect to correctly identifying **risky** applicants, which is the
business-relevant framing. Get this backwards and every metric in the
project is still numerically valid but means something different (and
wrong) when you explain it to a stakeholder.

## `features.py` — Why These Six New Features, Specifically

We don't throw every possible transformation at the data. Each engineered
feature has a one-sentence justification, right in the code:

- `debt_to_income`, `loan_to_income`, `price_to_income` — a ratio is more
  informative than either raw number alone. $5,000 of debt means something
  completely different for a $20k salary than a $200k one.
- `asset_to_amount` — a rough safety-net proxy: how much cushion does this
  applicant have relative to what they're borrowing?
- `seniority_to_age` — years-at-job alone conflates career stability with
  simply being older; the ratio isolates stability.

If you can't state a reason a feature might help in one sentence, it
probably shouldn't be in the pipeline — every added feature is also added
noise and added risk of a subtle bug.

## The Leakage-Safety Boundary (Read This Twice)

Every function in `features.py` only looks at **a single row's own
values**. None of them compute a mean, a median, or anything that requires
looking across multiple rows. That's deliberate: anything that needs to
LEARN something from data (like "what's the median income to fill in for
a missing value?") lives in `preprocessing.py` instead — covered in the
next doc — specifically so it can be correctly fit on training folds only.

If you ever add a feature that needs a dataset-wide statistic (a
population mean, a global category frequency), it does **not** belong in
this file. It belongs in a fittable transformer in `preprocessing.py`.
That boundary is the entire reason this codebase can't accidentally leak
information from validation into training.

## Try It Yourself

```bash
python -m src.data_loader     # loads and prints target balance
python -m src.features         # shows engineered feature stats
```
