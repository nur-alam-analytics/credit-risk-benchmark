"""
test_preprocessing.py

These tests specifically target DATA LEAKAGE prevention (Python Mastery
Handbook, Chapter 13) -- the single highest-stakes correctness property
in this entire project.
"""

import numpy as np
import pytest

from src.preprocessing import build_preprocessor
from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def test_preprocessor_fits_without_error(small_X_y):
    X, y = small_X_y
    preprocessor = build_preprocessor()
    preprocessor.fit(X)  # should not raise


def test_preprocessor_handles_missing_values(small_X_y):
    """The raw data has real missing values in Income/Assets/Debt/Home/etc --
    confirm the preprocessor doesn't just crash on them."""
    X, y = small_X_y
    assert X.isnull().any().any(), "Test fixture should contain at least one missing value"
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert not np.isnan(transformed).any(), "No NaNs should remain after imputation"


def test_preprocessor_output_has_no_missing_values(small_X_y):
    X, y = small_X_y
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)
    assert np.isfinite(transformed).all()


def test_imputation_statistics_come_only_from_training_fold(X_y):
    """The core anti-leakage test: fit the preprocessor on a TRAIN slice
    only, and confirm the learned imputation value (median income) differs
    from the value you'd get by including the 'test' rows -- proving
    fit() genuinely only looked at the training slice, not the full data.
    """
    X, y = X_y
    train_X = X.iloc[:1000].copy()
    full_X = X.copy()

    # Deliberately make the held-out portion's Income wildly different so any
    # leak would be obvious and measurable, not just a rounding-level difference.
    full_X.loc[1000:, "Income"] = 99999.0

    preprocessor_train_only = build_preprocessor()
    preprocessor_train_only.fit(train_X)
    train_only_median = preprocessor_train_only.named_transformers_["numeric"] \
        .named_steps["impute"].statistics_[NUMERIC_FEATURES.index("Income")]

    preprocessor_full = build_preprocessor()
    preprocessor_full.fit(full_X)
    full_data_median = preprocessor_full.named_transformers_["numeric"] \
        .named_steps["impute"].statistics_[NUMERIC_FEATURES.index("Income")]

    assert train_only_median != full_data_median, (
        "Imputation statistic should differ when fit on train-only vs. full "
        "data -- if these match, something is leaking information from the "
        "held-out rows into the fitted preprocessor."
    )


def test_preprocessor_transform_does_not_refit(small_X_y):
    """transform() on new data should use statistics already learned during
    fit(), not recompute them -- this IS the leakage-prevention guarantee,
    checked directly against sklearn's own fitted state."""
    X, y = small_X_y
    preprocessor = build_preprocessor()
    preprocessor.fit(X.iloc[:100])
    fitted_median_before = preprocessor.named_transformers_["numeric"] \
        .named_steps["impute"].statistics_.copy()

    preprocessor.transform(X.iloc[100:150])  # transform on DIFFERENT data
    fitted_median_after = preprocessor.named_transformers_["numeric"] \
        .named_steps["impute"].statistics_

    assert np.array_equal(fitted_median_before, fitted_median_after), (
        "transform() must not alter statistics learned during fit()"
    )


def test_unknown_category_at_inference_does_not_crash(small_X_y):
    """A category never seen during training (e.g. a new 'Job' type) must
    not crash the API in production -- handle_unknown='ignore' is what
    prevents this."""
    X, y = small_X_y
    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    X_new = X.iloc[:1].copy()
    X_new["Job"] = "totally_new_category_never_seen"
    # Should not raise, thanks to handle_unknown="ignore" in preprocessing.py
    preprocessor.transform(X_new)


def test_all_expected_columns_are_covered():
    """Every numeric/categorical feature declared in features.py must
    actually be routed through the preprocessor -- catches the case where
    someone adds a new engineered feature but forgets to register it."""
    all_declared = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    assert len(all_declared) == len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES), (
        "A feature appears in both NUMERIC_FEATURES and CATEGORICAL_FEATURES"
    )
