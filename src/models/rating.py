"""Rating prediction models.

* Restaurant level: predict a restaurant's average rating from its attributes
  (cost, cuisines, collections, opening hours). Review-based features are never
  used here because they contain the rating itself (leakage).
* Review level: predict the star rating of a single review from its text.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RepeatedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import ATTRIBUTE_FEATURES, cuisine_feature_columns
from src.models.sentiment import build_tfidf_vectorizer

RANDOM_STATE = 42


# ----------------------------------------------------------------- restaurant level
def restaurant_feature_columns(features: pd.DataFrame) -> list[str]:
    """Attribute features plus cuisine flags (no review-based features)."""
    return ATTRIBUTE_FEATURES + cuisine_feature_columns(features)


def build_restaurant_models(random_state: int = RANDOM_STATE) -> dict:
    """Candidate models, from a trivial baseline to flexible ensembles.

    The ensembles are kept shallow and regularised because there are only about 100 restaurants.
    """
    return {
        "Mean baseline": DummyRegressor(),
        "Cost only (linear)": Pipeline(
            [
                ("select", ColumnTransformer([("cost", "passthrough", ["log_cost"])])),
                ("regression", LinearRegression()),
            ]
        ),
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))),
        "Random forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.5, random_state=random_state
        ),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=random_state
        ),
    }


def cross_validate_models(
    models: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, n_repeats: int = 10,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Repeated K-fold scores of every model, one row per model and fold."""
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for name, model in models.items():
        result = cross_validate(
            model, X, y, cv=cv,
            scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
        )
        rows.append(
            pd.DataFrame(
                {
                    "model": name,
                    "rmse": -result["test_neg_root_mean_squared_error"],
                    "mae": -result["test_neg_mean_absolute_error"],
                    "r2": result["test_r2"],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def summarize_cv(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric per model."""
    summary = scores.groupby("model", sort=False).agg(
        rmse=("rmse", "mean"), rmse_std=("rmse", "std"),
        mae=("mae", "mean"), r2=("r2", "mean"), r2_std=("r2", "std"),
    )
    return summary


def regression_report(y_true, y_pred) -> dict:
    """RMSE, MAE and R squared."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def bootstrap_ci(y_true, y_pred, metric: str = "rmse", n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of a metric: shows how uncertain a small test set is."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y_true), len(y_true))
        values.append(regression_report(y_true[index], y_pred[index])[metric])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


# --------------------------------------------------------------------- review level
def build_review_rating_model(alpha: float = 1.0) -> Pipeline:
    """TF-IDF followed by ridge regression: predicts the star rating from review text."""
    return Pipeline([("tfidf", build_tfidf_vectorizer()), ("ridge", Ridge(alpha=alpha))])


def out_of_fold_review_ratings(reviews: pd.DataFrame, alpha: float = 1.0, n_splits: int = 5) -> np.ndarray:
    """Predicted rating (clipped to 1-5) for every review from a model that never saw its restaurant."""
    predictions = cross_val_predict(
        build_review_rating_model(alpha), reviews["review"], reviews["rating"],
        groups=reviews["restaurant"], cv=GroupKFold(n_splits=n_splits),
    )
    return np.clip(predictions, 1, 5)


def within_one_star(y_true, y_pred) -> float:
    """Share of predictions that are at most one star away from the real rating."""
    return float((np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1).mean())
