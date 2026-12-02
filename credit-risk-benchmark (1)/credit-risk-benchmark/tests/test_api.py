"""
test_api.py

API-level tests using FastAPI's TestClient -- these confirm the serving
layer's contract (validation, response shape, error handling) independent
of whether the model itself is highly accurate.

NOTE: These tests require results/best_model.pkl to exist, which is
gitignored (it's a ~700KB binary artifact, not source code) -- run
`python -m src.train` once before running this file. Rather than fail with
a confusing error, we skip with a clear, actionable message if it's missing.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODEL_EXISTS = Path("results/best_model.pkl").exists()
pytestmark = pytest.mark.skipif(
    not MODEL_EXISTS,
    reason="results/best_model.pkl not found -- run `python -m src.train` first",
)

from src.serve import app

client = TestClient(app)

VALID_PAYLOAD = {
    "seniority": 5, "home": "rent", "time": 48, "age": 32,
    "marital": "married", "records": "no", "job": "fixed",
    "expenses": 60, "income": 150, "assets": 3000, "debt": 0,
    "amount": 1200, "price": 1600,
}


def test_health_check_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid_payload_returns_200():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200


def test_predict_response_has_expected_fields():
    response = client.post("/predict", json=VALID_PAYLOAD)
    body = response.json()
    assert "risk_probability" in body
    assert "predicted_label" in body
    assert "model_used" in body
    assert body["decision_threshold"] == 0.5


def test_predict_probability_is_in_valid_range():
    response = client.post("/predict", json=VALID_PAYLOAD)
    probability = response.json()["risk_probability"]
    assert 0.0 <= probability <= 1.0


def test_predict_label_is_good_or_bad():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.json()["predicted_label"] in {"good", "bad"}


def test_predict_rejects_negative_income():
    bad_payload = dict(VALID_PAYLOAD, income=-100)
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422  # pydantic validation error


def test_predict_rejects_zero_income():
    """income=0 would divide-by-zero in debt_to_income/loan_to_income
    feature engineering -- pydantic's gt=0 constraint must catch this
    before it ever reaches that code."""
    bad_payload = dict(VALID_PAYLOAD, income=0)
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_missing_required_field():
    incomplete_payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "income"}
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422


def test_predict_rejects_age_out_of_bounds():
    bad_payload = dict(VALID_PAYLOAD, age=150)
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_handles_unseen_category_gracefully():
    """A category the training data never saw (e.g. a new Job type) should
    be handled by the preprocessor's handle_unknown='ignore', not crash
    the API with a 500 error."""
    payload = dict(VALID_PAYLOAD, job="astronaut")
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
