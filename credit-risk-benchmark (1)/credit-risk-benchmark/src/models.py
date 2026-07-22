"""
models.py

WHY THIS MODULE EXISTS
-----------------------
Centralizes model definitions behind one function so nothing else in the
codebase hardcodes a specific sklearn class -- this is the Factory pattern
(Python Mastery Handbook, Appendix B1) applied to model selection. Adding a
6th model family later means adding one entry here, not hunting through
training/benchmarking/serving code for every place a model gets constructed.

Every model is wrapped in the SAME preprocessing Pipeline from
preprocessing.py, so the benchmark comparison in benchmark.py is a fair
comparison of MODEL FAMILIES, not an accident of one model getting better
preprocessing than another.

Concepts used here: Pipeline composition, why different model families
need different hyperparameter defaults, class_weight for imbalanced data
(our target is ~72/28, not extreme enough to need SMOTE, but skewed enough
that class_weight="balanced" is worth using as the sensible default).
"""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

from src.preprocessing import build_preprocessor


def get_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Return a dict of {model_name: full sklearn Pipeline} for every model
    family in the benchmark. Each pipeline is preprocessing + model, so
    calling .fit(X, y) on any of them is a complete, leakage-free training
    step -- exactly what benchmark.py's cross-validation loop needs.
    """
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=random_state, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1,
            eval_metric="logloss", random_state=random_state,
            # scale_pos_weight approximates class_weight="balanced" for XGBoost:
            # ratio of negative to positive class counts in the training data.
            scale_pos_weight=3200 / 1254,
        ),
        "SVM": SVC(
            kernel="rbf", probability=True, class_weight="balanced",
            random_state=random_state
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "NeuralNet": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=1000,
            early_stopping=True, random_state=random_state
        ),
    }

    pipelines = {
        name: Pipeline([("preprocessing", build_preprocessor()), ("model", model)])
        for name, model in models.items()
    }
    return pipelines


if __name__ == "__main__":
    from src.data_loader import load_raw_data, get_feature_target_split
    from src.features import add_engineered_features

    df = load_raw_data("data/raw/credit_data.csv")
    X, y = get_feature_target_split(df)
    X = add_engineered_features(X)

    pipelines = get_model_pipelines()
    print(f"Model families registered: {list(pipelines.keys())}")

    # Quick smoke test -- fit + predict each pipeline on the full dataset
    for name, pipe in pipelines.items():
        pipe.fit(X, y)
        acc = pipe.score(X, y)
        print(f"{name}: fit OK, training accuracy = {acc:.3f}")
