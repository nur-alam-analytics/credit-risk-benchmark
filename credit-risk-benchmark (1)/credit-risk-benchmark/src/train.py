"""
train.py

WHY THIS MODULE EXISTS
-----------------------
This is the single entry point that ties every other module together:
load data -> engineer features -> benchmark all models statistically ->
track every run in MLflow -> save the winning model to disk. Nothing about
model selection is hardcoded here -- the WINNER is whichever model the
statistical benchmark in benchmark.py actually determines is best, so
re-running this script after changing feature engineering or adding a
model automatically re-evaluates the decision instead of silently keeping
a stale "best model" assumption.

Concepts used here: experiment tracking (why "which hyperparameters gave
which score, three weeks ago?" needs to be an answerable question -- Python
Mastery Handbook, Chapter 15), model serialization.

Usage:
    python -m src.train
    python -m src.train --n-splits 10 --n-repeats 3
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from src.data_loader import load_raw_data, get_feature_target_split
from src.features import add_engineered_features
from src.models import get_model_pipelines
from src.benchmark import run_benchmark, build_leaderboard, compare_models


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and benchmark all credit-risk models")
    parser.add_argument("--data-path", type=str, default="data/raw/credit_data.csv")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--metric", type=str, default="f1")
    parser.add_argument("--model-out", type=str, default="results/best_model.pkl")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///mlflow.db")
    return parser


def main():
    args = build_arg_parser().parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("credit-risk-benchmark")

    print("Loading and preparing data...")
    df = load_raw_data(args.data_path)
    X, y = get_feature_target_split(df)
    X = add_engineered_features(X)

    pipelines = get_model_pipelines()

    print(f"\nRunning {args.n_splits}x{args.n_repeats} repeated stratified CV for {len(pipelines)} models...")
    results = run_benchmark(
        pipelines, X, y, metric=args.metric,
        n_splits=args.n_splits, n_repeats=args.n_repeats,
    )

    leaderboard = build_leaderboard(results)
    print("\n=== Leaderboard ===")
    print(leaderboard.to_string(index=False))

    # Log every model's CV results as its own MLflow run, so each is
    # individually comparable/filterable later in the MLflow UI.
    for name, result in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_family", name)
            mlflow.log_param("cv_n_splits", args.n_splits)
            mlflow.log_param("cv_n_repeats", args.n_repeats)
            mlflow.log_metric(f"mean_{args.metric}", result.mean)
            mlflow.log_metric(f"std_{args.metric}", result.std)
            ci_low, ci_high = result.confidence_interval()
            mlflow.log_metric("ci_95_low", ci_low)
            mlflow.log_metric("ci_95_high", ci_high)

    winner_name = leaderboard.iloc[0]["model"]
    runner_up_name = leaderboard.iloc[1]["model"]
    comparison = compare_models(results[winner_name], results[runner_up_name])

    print(f"\n=== Winner: {winner_name} ===")
    print(f"Statistically compared against runner-up ({runner_up_name}):")
    print(f"  {comparison.test_used}: p={comparison.p_value:.4f}, "
          f"Cohen's d={comparison.cohens_d:.3f}, "
          f"95% CI on diff=[{comparison.diff_ci[0]:.4f}, {comparison.diff_ci[1]:.4f}]")
    if comparison.significant:
        print(f"  -> The lead over {runner_up_name} IS statistically significant.")
    else:
        print(f"  -> The lead over {runner_up_name} is NOT statistically significant "
              f"-- treat these two models as roughly tied.")

    # Fit the winning pipeline on ALL available data (no held-out split needed
    # here -- the honest performance estimate already came from cross-validation
    # above; this final fit is purely to produce the artifact we'll deploy).
    winner_pipeline = pipelines[winner_name]
    winner_pipeline.fit(X, y)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_pipeline, args.model_out)
    print(f"\nSaved winning model ({winner_name}) to {args.model_out}")

    with mlflow.start_run(run_name=f"{winner_name}_final"):
        mlflow.log_param("model_family", winner_name)
        mlflow.log_param("selected_as", "benchmark_winner")
        # serialization_format="pickle": MLflow's newer default (skops) rejects
        # some numpy dtypes used internally by our sklearn Pipeline. Pickle is
        # the traditional, well-understood format -- fine here since we always
        # control both ends (we save it, we load it), unlike loading an
        # untrusted model from an external source.
        mlflow.sklearn.log_model(
            winner_pipeline, name="model", serialization_format="pickle"
        )

    summary = {
        "winner": winner_name,
        "runner_up": runner_up_name,
        "leaderboard": leaderboard.to_dict(orient="records"),
        "winner_vs_runner_up": {
            "test_used": comparison.test_used,
            "p_value": comparison.p_value,
            "cohens_d": comparison.cohens_d,
            "ci_95": list(comparison.diff_ci),
            "significant": comparison.significant,
        },
    }
    with open("results/training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved results/training_summary.json")


if __name__ == "__main__":
    main()
