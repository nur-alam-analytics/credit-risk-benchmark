"""
test_data_loader.py

These are DATA VALIDATION tests (Python Mastery Handbook, Chapter 14) --
they check that the raw data matches the schema/assumptions the rest of
the pipeline depends on, not the model's predictive quality.
"""

import pandas as pd
import pytest

from src.data_loader import load_raw_data, get_feature_target_split, DataValidationError


def test_load_raw_data_succeeds_on_real_file():
    df = load_raw_data("data/raw/credit_data.csv")
    assert len(df) > 0


def test_load_raw_data_drops_rownames_column():
    df = load_raw_data("data/raw/credit_data.csv")
    assert "rownames" not in df.columns


def test_load_raw_data_raises_on_missing_file():
    with pytest.raises(DataValidationError):
        load_raw_data("data/raw/does_not_exist.csv")


def test_load_raw_data_raises_on_missing_columns(tmp_path):
    bad_file = tmp_path / "bad.csv"
    pd.DataFrame({"Status": ["good", "bad"], "Age": [30, 40]}).to_csv(bad_file, index=False)
    with pytest.raises(DataValidationError):
        load_raw_data(bad_file)


def test_load_raw_data_raises_on_unexpected_target_values(tmp_path):
    df = load_raw_data("data/raw/credit_data.csv").copy()
    df.loc[0, "Status"] = "maybe"  # not a valid "good"/"bad" value
    bad_file = tmp_path / "bad_target.csv"
    df.to_csv(bad_file, index=False)
    with pytest.raises(DataValidationError):
        load_raw_data(bad_file)


def test_target_split_produces_binary_target(raw_df):
    X, y = get_feature_target_split(raw_df)
    assert set(y.unique()).issubset({0, 1})


def test_target_split_drops_unlabeled_rows(raw_df):
    df_with_nan_target = raw_df.copy()
    df_with_nan_target.loc[0, "Status"] = None
    X, y = get_feature_target_split(df_with_nan_target)
    assert len(X) == len(raw_df) - 1


def test_target_split_x_and_y_same_length(raw_df):
    X, y = get_feature_target_split(raw_df)
    assert len(X) == len(y)


def test_target_column_not_in_features(raw_df):
    X, y = get_feature_target_split(raw_df)
    assert "Status" not in X.columns
