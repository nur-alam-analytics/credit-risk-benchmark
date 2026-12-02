"""
serve.py

WHY THIS MODULE EXISTS
-----------------------
A trained model sitting in results/best_model.pkl creates zero business
value until something can actually call it. This wraps the winning
pipeline in a REST API with validated input -- pydantic rejects malformed
requests (wrong types, out-of-range values) before they ever reach the
model, which is the same input-validation discipline any production web
service needs (Python Mastery Handbook, Chapter 15 / Appendix A16).

Concepts used here: FastAPI + pydantic request validation, loading a
serialized sklearn Pipeline for inference, returning a probability
alongside a hard classification (never just the label alone -- the
probability is what lets a downstream system apply its OWN risk threshold
rather than being stuck with ours).

Run locally:
    uvicorn src.serve:app --reload --port 8000
Then visit http://127.0.0.1:8000/docs for interactive API docs.
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import add_engineered_features

MODEL_PATH = Path("results/best_model.pkl")
DEFAULT_DECISION_THRESHOLD = 0.5  # illustrative only; not optimized for lending outcomes

app = FastAPI(
    title="Credit Risk Benchmark API",
    description="Serves the statistically-selected best model from the benchmarking framework.",
    version="1.0.0",
)

_model = None  # loaded lazily on first request -- see get_model() below


def get_model():
    """Load the trained pipeline once and reuse it across requests.

    This is the Singleton pattern (Python Mastery Handbook, Appendix B3)
    applied to model loading -- we never want to deserialize a ~700KB model
    file from disk on every single request.
    """
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"No trained model found at {MODEL_PATH}. Run `python -m src.train` first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class CreditApplication(BaseModel):
    """The raw applicant fields the model needs. Field constraints here are
    the FIRST line of defense against bad input -- e.g., negative Income
    is rejected before it ever reaches the model, rather than silently
    producing a nonsensical prediction.
    """
    seniority: int = Field(ge=0, le=60, description="Years at current employer")
    home: str = Field(description="Housing situation, e.g. 'owner', 'rent', 'parents'")
    time: int = Field(gt=0, le=72, description="Requested loan duration in months")
    age: int = Field(ge=18, le=100)
    marital: str = Field(description="e.g. 'married', 'single', 'widow'")
    records: str = Field(description="'yes' or 'no' -- prior credit records/defaults")
    job: str = Field(description="e.g. 'fixed', 'freelance', 'partime'")
    expenses: float = Field(ge=0)
    income: float = Field(gt=0, description="Monthly income; must be > 0 for ratio features")
    assets: float = Field(ge=0)
    debt: float = Field(ge=0)
    amount: float = Field(gt=0, description="Requested loan amount")
    price: float = Field(gt=0, description="Total price of the item being financed")

    model_config = {
        "json_schema_extra": {
            "example": {
                "seniority": 5, "home": "rent", "time": 48, "age": 32,
                "marital": "married", "records": "no", "job": "fixed",
                "expenses": 60, "income": 150, "assets": 3000, "debt": 0,
                "amount": 1200, "price": 1600,
            }
        }
    }


class PredictionResponse(BaseModel):
    risk_probability: float = Field(description="Model-estimated probability for the 'bad' class; calibration has not been independently evaluated.")
    predicted_label: str = Field(description="Illustrative label using the fixed default threshold; not a lending decision.")
    decision_threshold: float = Field(description="Fixed 0.5 software default; not optimized for lending costs or policy.")
    model_used: str


@app.get("/health")
def health_check():
    """A minimal liveness check -- confirms the API is up AND the model
    file actually loaded, not just that the process is running."""
    try:
        model = get_model()
        return {"status": "ok", "model_loaded": model is not None}
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication):
    """Score a single credit application.

    Returns a PROBABILITY, not just a yes/no label -- so a caller can apply
    their own risk threshold (e.g., a stricter cutoff for larger loan
    amounts) rather than being locked into whatever default threshold we
    chose here.
    """
    model = get_model()

    # Map the API's lowercase field names back to the raw column names the
    # pipeline was trained on -- keeping the API's public contract clean
    # and Pythonic while the internal pipeline keeps its original schema.
    raw_row = pd.DataFrame([{
        "Seniority": application.seniority, "Home": application.home,
        "Time": application.time, "Age": application.age,
        "Marital": application.marital, "Records": application.records,
        "Job": application.job, "Expenses": application.expenses,
        "Income": application.income, "Assets": application.assets,
        "Debt": application.debt, "Amount": application.amount,
        "Price": application.price,
    }])

    # CRITICAL: apply the exact same feature engineering used at training
    # time. Skipping this (or reimplementing it slightly differently) is a
    # classic way "it worked in the notebook" fails in production --
    # training/serving skew (Python Mastery Handbook, Appendix D1/D4).
    engineered = add_engineered_features(raw_row)

    try:
        probability = model.predict_proba(engineered)[0][1]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    return PredictionResponse(
        risk_probability=round(float(probability), 4),
        predicted_label="bad" if probability > DEFAULT_DECISION_THRESHOLD else "good",
        decision_threshold=DEFAULT_DECISION_THRESHOLD,
        model_used=type(model.named_steps["model"]).__name__,
    )
