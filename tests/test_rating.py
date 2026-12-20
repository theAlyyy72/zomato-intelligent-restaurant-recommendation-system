"""Unit tests for the rating prediction helpers."""
import numpy as np
import pandas as pd

from src.models.rating import (
    bootstrap_ci,
    build_restaurant_models,
    build_review_rating_model,
    cross_validate_models,
    out_of_fold_review_ratings,
    regression_report,
    summarize_cv,
    within_one_star,
)


def _restaurant_data(n: int = 60):
    rng = np.random.default_rng(0)
    cost = rng.uniform(150, 2500, n)
    frame = pd.DataFrame({"log_cost": np.log1p(cost), "cuisine_count": rng.integers(1, 6, n)})
    target = pd.Series(2.5 + 0.5 * frame["log_cost"] + rng.normal(0, 0.1, n))
    return frame, target


def test_regression_report_perfect_and_constant_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    perfect = regression_report(y, y)
    assert perfect["rmse"] == 0 and perfect["r2"] == 1
    constant = regression_report(y, np.full(4, y.mean()))
    assert abs(constant["r2"]) < 1e-9


def test_bootstrap_ci_contains_the_point_estimate():
    y = np.linspace(1, 5, 40)
    predicted = y + np.random.default_rng(1).normal(0, 0.3, 40)
    low, high = bootstrap_ci(y, predicted, "rmse", n_boot=300)
    assert low <= regression_report(y, predicted)["rmse"] <= high


def test_cross_validated_models_beat_the_mean_baseline_on_a_clear_signal():
    X, y = _restaurant_data()
    models = build_restaurant_models()
    summary = summarize_cv(cross_validate_models(models, X, y, n_splits=3, n_repeats=2))
    assert list(summary.index) == list(models)
    assert summary.loc["Ridge regression", "rmse"] < summary.loc["Mean baseline", "rmse"]
    assert summary.loc["Cost only (linear)", "r2"] > 0.8


def test_review_rating_model_learns_words_and_out_of_fold_is_clipped():
    rows = []
    for restaurant in range(10):
        for _ in range(4):
            rows.append((f"R{restaurant}", "excellent delicious wonderful food", 5.0))
            rows.append((f"R{restaurant}", "awful terrible disgusting food", 1.0))
    reviews = pd.DataFrame(rows, columns=["restaurant", "review", "rating"])
    model = build_review_rating_model().fit(reviews["review"], reviews["rating"])
    assert model.predict(["excellent delicious"])[0] > model.predict(["awful terrible"])[0]
    predictions = out_of_fold_review_ratings(reviews, n_splits=5)
    assert predictions.min() >= 1 and predictions.max() <= 5
    assert within_one_star(reviews["rating"], predictions) > 0.9


def test_within_one_star_counts_close_predictions():
    assert within_one_star([1, 3, 5], [1.5, 4.5, 3.0]) == 1 / 3
