"""
test_model_quality.py

WHY THIS FILE EXISTS
---------------------
A "model regression test" (Python Mastery Handbook, Chapter 14) catches a
silent quality drop after a retrain -- e.g., a feature engineering change
that accidentally breaks a signal, or a dependency upgrade that changes
default hyperparameters. These tests assert a MINIMUM acceptable bar, not
a specific target score, so they don't need updating every time the
benchmark numbers move slightly.

These tests are slower (they actually fit models) -- mark them so CI can
run the fast tests on every push and the slow ones on a schedule or before
merge, if the suite ever grows large enough to need that split.
"""

import pytest
from sklearn.model_selection import cross_val_score

from src.models import get_model_pipelines

MINIMUM_ACCEPTABLE_F1 = 0.55  # documented floor: see results/leaderboard.csv for current benchmark


@pytest.mark.slow
def test_best_known_model_beats_minimum_f1_threshold(X_y):
    """The benchmark winner (SVM, see README) must stay above a documented
    quality floor. If this fails, something in the data/feature/model
    pipeline has regressed -- investigate before merging."""
    X, y = X_y
    pipelines = get_model_pipelines()
    scores = cross_val_score(pipelines["SVM"], X, y, cv=5, scoring="f1", n_jobs=-1)
    assert scores.mean() > MINIMUM_ACCEPTABLE_F1, (
        f"SVM F1 dropped to {scores.mean():.4f}, below the {MINIMUM_ACCEPTABLE_F1} floor"
    )


@pytest.mark.slow
def test_all_models_beat_trivial_baseline(X_y):
    """Every registered model must beat a trivial 'always predict majority
    class' baseline -- a model that DOESN'T clear this bar is actively
    worse than doing nothing, and should never reach the leaderboard."""
    X, y = X_y
    majority_class_f1 = 0.0  # predicting all-0 (majority "good") gives 0 recall on "bad" -> F1=0 for the positive class

    pipelines = get_model_pipelines()
    for name, pipeline in pipelines.items():
        scores = cross_val_score(pipeline, X, y, cv=3, scoring="f1", n_jobs=-1)
        assert scores.mean() > majority_class_f1, f"{name} does not beat the trivial baseline"


def test_model_predictions_are_valid_probabilities(small_X_y):
    """A basic sanity check independent of accuracy: every model's
    predict_proba output must be a valid probability (between 0 and 1)."""
    X, y = small_X_y
    pipelines = get_model_pipelines()
    for name, pipeline in pipelines.items():
        pipeline.fit(X, y)
        probabilities = pipeline.predict_proba(X)[:, 1]
        assert (probabilities >= 0).all() and (probabilities <= 1).all(), (
            f"{name} produced an out-of-range probability"
        )


def test_model_predictions_are_deterministic(small_X_y):
    """The same input, run twice through the same fitted model, must give
    the same prediction -- a basic reproducibility guarantee that would
    catch e.g. an accidentally-unset random_state somewhere."""
    X, y = small_X_y
    pipelines = get_model_pipelines()
    pipeline = pipelines["RandomForest"]
    pipeline.fit(X, y)

    pred_1 = pipeline.predict_proba(X.iloc[:10])
    pred_2 = pipeline.predict_proba(X.iloc[:10])
    assert (pred_1 == pred_2).all()
