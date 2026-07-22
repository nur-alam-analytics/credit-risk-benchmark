"""
data_loader.py

WHY THIS MODULE EXISTS
-----------------------
Every ML pipeline should have ONE place responsible for turning a raw file
on disk into a clean, validated DataFrame the rest of the code can trust.
Without this, "load the CSV" logic (and its assumptions about column names,
types, and target encoding) ends up copy-pasted across training scripts,
notebooks, and the API — and drifts out of sync.

Concepts used here: data validation, schema checks (Python Mastery Handbook,
Chapter 14 — "testing ML code specifically").
"""

from pathlib import Path
import pandas as pd

# The exact schema we expect. If the raw file's columns ever change
# (a new export, a renamed column upstream), we want a loud, immediate
# failure here -- not a silent shape mismatch three steps into training.
EXPECTED_COLUMNS = {
    "Status", "Seniority", "Home", "Time", "Age", "Marital", "Records",
    "Job", "Expenses", "Income", "Assets", "Debt", "Amount", "Price",
}

TARGET_COLUMN = "Status"
POSITIVE_CLASS = "bad"  # "bad" credit risk is our positive class (the event we want to predict)


class DataValidationError(Exception):
    """Raised when the raw data doesn't match the schema this pipeline expects."""
    pass


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the raw credit_data.csv file and run basic sanity checks.

    Args:
        path: path to the raw CSV file.

    Returns:
        A validated pandas DataFrame with the original raw columns
        (no cleaning/encoding applied yet -- that's preprocessing.py's job).

    Raises:
        DataValidationError: if the file is missing expected columns, the
            target has unexpected values, or the file is empty.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(f"Data file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise DataValidationError("Loaded data file is empty")

    # The raw R export includes a meaningless row-number column -- drop it here,
    # once, so nothing downstream has to remember to do it.
    if "rownames" in df.columns:
        df = df.drop(columns=["rownames"])

    missing_cols = EXPECTED_COLUMNS - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"Missing expected columns: {missing_cols}")

    unexpected_targets = set(df[TARGET_COLUMN].dropna().unique()) - {"good", "bad"}
    if unexpected_targets:
        raise DataValidationError(
            f"Target column contains unexpected values: {unexpected_targets}"
        )

    return df


def get_feature_target_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a validated DataFrame into features (X) and a binary target (y).

    The target is encoded as 1 = "bad" (defaulted/high credit risk),
    0 = "good" -- so every downstream metric (precision, recall, etc.)
    is interpreted with respect to CORRECTLY FLAGGING RISKY APPLICANTS,
    which is the business-relevant framing for a credit risk model.
    """
    df = df.dropna(subset=[TARGET_COLUMN])  # can't train/evaluate on an unlabeled row
    X = df.drop(columns=[TARGET_COLUMN])
    y = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
    return X, y


if __name__ == "__main__":
    # Quick manual smoke test: `python -m src.data_loader`
    data = load_raw_data("data/raw/credit_data.csv")
    X, y = get_feature_target_split(data)
    print(f"Loaded {len(data)} rows, {X.shape[1]} features")
    print(f"Target balance:\n{y.value_counts(normalize=True)}")
