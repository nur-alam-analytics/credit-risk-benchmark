# 07 — Serving the Model with FastAPI

**Concepts used here:** REST API design, pydantic input validation, the
Singleton pattern, training/serving skew.
**Source file:** `src/serve.py`

## From Trained Model to Something That Creates Value

A `.pkl` file on disk is worth nothing until something can call it. This
module wraps the benchmark's winning pipeline in a REST API — the same
pattern used to put virtually any model into production.

## Input Validation Happens Before the Model Ever Sees the Request

```python
class CreditApplication(BaseModel):
    income: float = Field(gt=0, description="Monthly income; must be > 0 for ratio features")
    age: int = Field(ge=18, le=100)
    ...
```

Pydantic rejects malformed requests — negative income, an age of 200, a
missing required field — with an automatic `422` response, before a single
line of our own code runs. This matters beyond just "catching typos": our
feature engineering computes `Debt / Income`. If income could be zero,
that's a `ZeroDivisionError` waiting to crash a production request.
`Field(gt=0)` makes that mathematically impossible to reach — the
constraint is enforced at the API boundary, not hoped-for downstream.
`tests/test_api.py::test_predict_rejects_zero_income` verifies this
directly.

## Loading the Model Exactly Once — The Singleton Pattern

```python
_model = None

def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model
```

This is the Singleton pattern (Python Mastery Handbook, Appendix B3),
applied to a real, practical problem: the serialized pipeline is roughly
700KB. Deserializing it from disk on every single request would add
unnecessary latency to every prediction. Loading it once, lazily, on the
first request, and reusing that same in-memory object afterward, is the
standard pattern for this — the same idea behind Flask/FastAPI's typical
"load model at startup" pattern, just triggered on first use instead of
at import time.

## Preventing Training/Serving Skew

```python
from src.features import add_engineered_features
...
engineered = add_engineered_features(raw_row)
```

This is the single most important line in this file. The API calls the
**exact same function** used during training to build engineered features
— not a reimplementation, not a "close enough" copy. If these two code
paths ever drifted apart (e.g., someone tweaks the ratio calculation in
one place but not the other), the model would silently receive different
features at serving time than it was trained on — a bug that produces
confidently wrong predictions with no error message at all. See the
Python Mastery Handbook's Appendix D1 case study for a real story about
exactly this failure mode.

## Returning a Model-Estimated Probability, Not Just a Label

```python
return PredictionResponse(
    risk_probability=round(float(probability), 4),
    predicted_label="bad" if probability > 0.5 else "good",
    ...
)
```

The endpoint returns the model's estimated probability and a label created
using a fixed 0.5 cutoff. That cutoff is an illustrative software default,
not a threshold selected from lending economics or regulatory requirements.
The project has not demonstrated probability calibration, cost-sensitive
threshold optimization, fairness across applicant groups, or performance
on a current lender population. A returned probability must not be treated
as a calibrated default likelihood, and the label must not be used as an
automated approval or rejection decision. Before any decision-support use,
evaluate calibration, false-positive/false-negative costs, subgroup
performance, adverse-action explanation requirements and applicable
regulation with qualified risk and compliance teams.

## Try It Yourself

```bash
uvicorn src.serve:app --reload --port 8000
# then open http://127.0.0.1:8000/docs for interactive, auto-generated API docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "seniority": 5, "home": "rent", "time": 48, "age": 32,
  "marital": "married", "records": "no", "job": "fixed",
  "expenses": 60, "income": 150, "assets": 3000, "debt": 0,
  "amount": 1200, "price": 1600
}'
```
