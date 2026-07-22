"""
preprocessing.py

WHY THIS MODULE EXISTS
-----------------------
This is the single most important file for correctness in the entire
project. Every statistic used to clean or scale data (medians for
imputation, means/stds for scaling, category lists for encoding) MUST be
learned only from the training fold and then applied unchanged to the
validation/test fold -- never the reverse. Getting this wrong is called
DATA LEAKAGE, and it's the #1 reason a model looks great in development and
fails in production (Python Mastery Handbook, Chapter 13 / Appendix D1).

We enforce this structurally, not by discipline: everything here is wrapped
in an sklearn `Pipeline` + `ColumnTransformer`, so `.fit()` is only ever
called on a training fold by the benchmarking code in benchmark.py, and
every other fold only ever sees `.transform()`. It is not possible to
misuse this object and leak information, which is the entire point.

Concepts used here: data leakage prevention, ColumnTransformer, standard
scaling (why distance/gradient-based models need it, tree-based ones
don't -- ML Math Handbook Chapter 15 note on this), median imputation
(robust to outliers vs. mean imputation).
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build the shared preprocessing pipeline used by every model in the benchmark.

    Numeric columns: median imputation (robust to the heavy right-skew we
    see in Income/Assets/Debt -- a mean would be pulled by outliers) then
    standard scaling (required for Logistic Regression, SVM, and the
    neural network; harmless for the tree-based models, which ignore
    monotonic scaling entirely).

    Categorical columns: most-frequent imputation for the handful of
    missing values, then one-hot encoding with unknown categories ignored
    (so serving never crashes on a category the training data didn't
    happen to contain).
    """
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor


if __name__ == "__main__":
    from src.data_loader import load_raw_data, get_feature_target_split
    from src.features import add_engineered_features

    df = load_raw_data("data/raw/credit_data.csv")
    X, y = get_feature_target_split(df)
    X = add_engineered_features(X)

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    print(f"Input shape: {X.shape}")
    print(f"Transformed shape: {X_transformed.shape}")
    print(f"(Categorical one-hot encoding expanded the column count, as expected)")
