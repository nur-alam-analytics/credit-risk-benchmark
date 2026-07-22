"""
features.py

WHY THIS MODULE EXISTS
-----------------------
Raw columns rarely ARE the best predictive features -- they're just the
best RAW MATERIAL for building them. This module adds a small number of
engineered features, each with a stated business/statistical reason,
rather than throwing every possible transformation at the wall.

Every function here is a plain, stateless transform (no .fit()/.transform()
needed) -- they only look at a SINGLE row's own values, so they can never
leak information from other rows or from train into test. Anything that
needs to LEARN something from the training data (like a mean to impute
with) lives in preprocessing.py instead, specifically because that
distinction is what prevents data leakage (Python Mastery Handbook,
Chapter 13).

Concepts used here: feature engineering, ratio features, domain reasoning
about credit risk (ML Math Handbook has the general theory; the specific
feature choices here are domain judgment, explained inline).
"""

import pandas as pd
import numpy as np


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to the raw feature set.

    Each new feature is added with a one-line justification in the comments
    below -- if you can't state a reason a feature might help the model,
    it doesn't belong here.
    """
    X = X.copy()

    # debt_to_income: raw Debt and Income in isolation are less informative
    # than their RATIO -- a $5,000 debt means something very different for
    # someone earning $20k/year vs $200k/year. This is the single most
    # standard engineered feature in real credit risk scoring.
    X["debt_to_income"] = X["Debt"] / X["Income"].replace(0, np.nan)

    # loan_to_income: same reasoning, applied to the requested loan Amount
    # rather than existing Debt -- captures "how big is this ask relative
    # to what they earn."
    X["loan_to_income"] = X["Amount"] / X["Income"].replace(0, np.nan)

    # payment_burden: Price is the total cost of the item being financed;
    # comparing it against Income gives a sense of overall financial stretch
    # distinct from the loan amount alone (e.g., a large down payment
    # changes Amount but not Price).
    X["price_to_income"] = X["Price"] / X["Income"].replace(0, np.nan)

    # asset_cushion: Assets relative to the loan Amount -- a rough proxy for
    # how much of a safety net the applicant has if income is disrupted.
    X["asset_to_amount"] = X["Assets"] / X["Amount"].replace(0, np.nan)

    # seniority_ratio: job Seniority (years at current employer) relative to
    # Age captures employment STABILITY, not just tenure -- five years at
    # one job means something different at age 25 vs age 55.
    X["seniority_to_age"] = X["Seniority"] / X["Age"].replace(0, np.nan)

    # has_records: Records is already binary (yes/no) in the raw data, but we
    # keep this explicit boolean-int version so it survives numeric-only
    # feature importance plots and correlation matrices cleanly.
    X["has_records"] = (X["Records"] == "yes").astype(int)

    return X


# Which raw + engineered columns are numeric vs categorical determines how
# they're preprocessed (Chapter "preprocessing.py" below) -- defined once,
# here, so training and serving can never disagree about it.
NUMERIC_FEATURES = [
    "Seniority", "Time", "Age", "Expenses", "Income", "Assets", "Debt",
    "Amount", "Price", "debt_to_income", "loan_to_income", "price_to_income",
    "asset_to_amount", "seniority_to_age",
]

CATEGORICAL_FEATURES = ["Home", "Marital", "Records", "Job"]


if __name__ == "__main__":
    from src.data_loader import load_raw_data, get_feature_target_split

    df = load_raw_data("data/raw/credit_data.csv")
    X, y = get_feature_target_split(df)
    X_eng = add_engineered_features(X)
    print(f"Original features: {X.shape[1]}, after engineering: {X_eng.shape[1]}")
    print(X_eng[NUMERIC_FEATURES].describe().T[["mean", "std", "min", "max"]])
