"""
conftest.py

WHY THIS FILE EXISTS
---------------------
Shared pytest fixtures live here so every test file gets consistent, DRY
setup instead of each one reloading and re-preparing data independently
(Python Mastery Handbook, Appendix A10 — pytest fixtures).
"""

import pytest

from src.data_loader import load_raw_data, get_feature_target_split
from src.features import add_engineered_features
from src.models import get_model_pipelines


@pytest.fixture(scope="session")
def raw_df():
    """The raw, validated DataFrame -- loaded once per test session, not per test."""
    return load_raw_data("data/raw/credit_data.csv")


@pytest.fixture(scope="session")
def X_y(raw_df):
    """Features and target split from the raw data, engineered features included."""
    X, y = get_feature_target_split(raw_df)
    X = add_engineered_features(X)
    return X, y


@pytest.fixture(scope="session")
def small_X_y(X_y):
    """A small (200-row) slice for tests that just need SOME data quickly,
    e.g. confirming a pipeline fits without error -- no need to burn time
    fitting 6 models on the full 4,454 rows for a smoke test."""
    X, y = X_y
    return X.iloc[:200], y.iloc[:200]


@pytest.fixture
def sample_pipelines():
    """Fresh, unfitted pipelines for tests that need to fit their own copy."""
    return get_model_pipelines()
