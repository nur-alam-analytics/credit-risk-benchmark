"""
evaluate.py

WHY THIS MODULE EXISTS
-----------------------
A single F1 score tells you nothing about WHY a model performs the way it
does -- whether it's underfitting (high bias) or overfitting (high
variance). A learning curve -- training and validation score plotted
against increasing training-set size -- makes the bias-variance tradeoff
visible directly (ML Math Handbook, Chapter 14; Python Mastery Handbook,
Chapter 11).

Concepts used here: learning curves, the bias-variance tradeoff, and why
the GAP between train and validation score (not just their absolute
values) is the diagnostic signal to read.
"""

import matplotlib
matplotlib.use("Agg")  # headless rendering -- this runs in scripts/CI, not notebooks
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve


def plot_learning_curve(pipeline, X, y, model_name: str, output_path: str,
                          cv: int = 5, scoring: str = "f1") -> None:
    """Generate and save a learning curve for the given model pipeline.

    Reading this plot:
      - Both curves low, close together  -> high bias (underfitting):
        more data won't help; the model itself is too simple.
      - Large, persistent gap between train (high) and validation (lower)
        -> high variance (overfitting): more data, regularization, or a
        simpler model would help.
      - Both curves converging to a reasonably high score -> a well-fit
        model for the amount of data available.
    """
    train_sizes, train_scores, val_scores = learning_curve(
        pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 8), random_state=42,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, "o-", label="Training score", color="#2F5496")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#2F5496")
    plt.plot(train_sizes, val_mean, "o-", label="Validation score", color="#C0392B")
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#C0392B")

    plt.title(f"Learning Curve — {model_name}")
    plt.xlabel("Training examples")
    plt.ylabel(f"{scoring.upper()} score")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    final_gap = train_mean[-1] - val_mean[-1]
    print(f"{model_name}: final train={train_mean[-1]:.4f}, val={val_mean[-1]:.4f}, gap={final_gap:.4f}")
    if final_gap > 0.08:
        print(f"  -> Notable train/validation gap: signs of overfitting (high variance).")
    else:
        print(f"  -> Train and validation scores are close: well-fit for this data size.")


if __name__ == "__main__":
    from src.data_loader import load_raw_data, get_feature_target_split
    from src.features import add_engineered_features
    from src.models import get_model_pipelines

    df = load_raw_data("data/raw/credit_data.csv")
    X, y = get_feature_target_split(df)
    X = add_engineered_features(X)

    pipelines = get_model_pipelines()
    # Diagnose the benchmark winner (SVM) -- see results/leaderboard.csv
    plot_learning_curve(pipelines["SVM"], X, y, "SVM", "results/learning_curve_svm.png")
    plot_learning_curve(pipelines["RandomForest"], X, y, "RandomForest", "results/learning_curve_rf.png")
