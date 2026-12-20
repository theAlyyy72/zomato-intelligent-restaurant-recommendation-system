"""Restaurant clustering helpers (K-Means, hierarchical, Gaussian mixture)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# Business dimensions used for segmentation: price, quality, review engagement,
# menu breadth and Zomato visibility. Redundant features (rating spread, share of
# low ratings, sentiment) are left out because they repeat the average rating.
CLUSTERING_FEATURES = [
    "log_cost",
    "avg_rating",
    "avg_review_words",
    "pct_with_pictures",
    "cuisine_count",
    "collection_count",
    "pct_experienced_reviewers",
]


def scale_features(df: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, StandardScaler]:
    """Standardise the chosen columns (mean 0, standard deviation 1)."""
    scaler = StandardScaler()
    return scaler.fit_transform(df[columns]), scaler


def _quality_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }


def evaluate_k_range(X: np.ndarray, k_values, n_init: int = 20) -> pd.DataFrame:
    """Fit K-Means for each k and report inertia and cluster quality scores."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": model.inertia_, **_quality_metrics(X, model.labels_)})
    return pd.DataFrame(rows)


def compare_algorithms(X: np.ndarray, k: int) -> pd.DataFrame:
    """Compare K-Means, Ward hierarchical clustering and a Gaussian mixture for one k."""
    labelings = {
        "K-Means": KMeans(k, n_init=50, random_state=RANDOM_STATE).fit_predict(X),
        "Hierarchical (Ward)": AgglomerativeClustering(k, linkage="ward").fit_predict(X),
        "Gaussian Mixture": GaussianMixture(k, n_init=10, random_state=RANDOM_STATE).fit(X).predict(X),
    }
    rows = []
    for name, labels in labelings.items():
        rows.append(
            {
                "algorithm": name,
                **_quality_metrics(X, labels),
                "cluster_sizes": sorted(np.bincount(labels).tolist(), reverse=True),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    """Fit the final K-Means model."""
    return KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(X)


def relabel_by_order(labels: np.ndarray, reference: pd.Series) -> np.ndarray:
    """Renumber clusters so that cluster 0 has the lowest mean of reference.

    K-Means numbers clusters arbitrarily; this makes the numbering repeatable.
    """
    order = pd.Series(reference.to_numpy()).groupby(labels).mean().sort_values().index
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[label] for label in labels])


def bootstrap_stability(X: np.ndarray, k: int, n_boot: int = 50, seed: int = 0) -> np.ndarray:
    """Adjusted Rand index between the full fit and models fitted on bootstrap samples.

    Values near 1 mean the same segments are found on resampled data.
    """
    rng = np.random.default_rng(seed)
    reference = fit_kmeans(X, k).labels_
    scores = []
    for _ in range(n_boot):
        sample = rng.choice(len(X), len(X), replace=True)
        model = KMeans(k, n_init=20, random_state=int(rng.integers(1_000_000))).fit(X[sample])
        scores.append(adjusted_rand_score(reference, model.predict(X)))
    return np.array(scores)


def profile_clusters(df: pd.DataFrame, labels: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Mean of each column per cluster, with the cluster size."""
    data = df[columns].assign(cluster=labels)
    profile = data.groupby("cluster").mean()
    profile.insert(0, "restaurants", data.groupby("cluster").size())
    return profile
