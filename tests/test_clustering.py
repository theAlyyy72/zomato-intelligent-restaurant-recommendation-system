"""Unit tests for the clustering helpers."""
import numpy as np
import pandas as pd

from src.models.clustering import (
    bootstrap_stability,
    compare_algorithms,
    evaluate_k_range,
    fit_kmeans,
    profile_clusters,
    relabel_by_order,
    scale_features,
)


def _three_blobs() -> np.ndarray:
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [8, 8], [-8, 8]])
    return np.vstack([rng.normal(c, 0.5, size=(30, 2)) for c in centers])


def test_scale_features_gives_zero_mean_unit_std():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 50.0]})
    X, _ = scale_features(df, ["a", "b"])
    assert np.allclose(X.mean(axis=0), 0)
    assert np.allclose(X.std(axis=0), 1)


def test_evaluate_k_range_prefers_true_number_of_clusters():
    result = evaluate_k_range(_three_blobs(), range(2, 7))
    assert result.loc[result["silhouette"].idxmax(), "k"] == 3
    assert result["inertia"].is_monotonic_decreasing


def test_compare_algorithms_returns_one_row_per_algorithm():
    result = compare_algorithms(_three_blobs(), 3)
    assert len(result) == 3
    assert (result["silhouette"] > 0.7).all()


def test_relabel_by_order_makes_cluster_zero_the_lowest():
    labels = np.array([2, 2, 0, 0, 1, 1])
    reference = pd.Series([10.0, 12.0, 100.0, 90.0, 50.0, 55.0])
    relabeled = relabel_by_order(labels, reference)
    assert relabeled.tolist() == [0, 0, 2, 2, 1, 1]


def test_bootstrap_stability_is_high_for_clear_clusters():
    scores = bootstrap_stability(_three_blobs(), 3, n_boot=10)
    assert scores.mean() > 0.95


def test_profile_clusters_reports_sizes_and_means():
    X = _three_blobs()
    labels = fit_kmeans(X, 3).labels_
    df = pd.DataFrame(X, columns=["x", "y"])
    profile = profile_clusters(df, labels, ["x", "y"])
    assert profile["restaurants"].sum() == len(X)
    assert len(profile) == 3
