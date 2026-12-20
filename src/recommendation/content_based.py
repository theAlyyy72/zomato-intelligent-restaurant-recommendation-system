"""Content-based restaurant recommender.

The data has no user-to-restaurant history and no coordinates, so recommendations
are based on what we know about the restaurants themselves: cuisines, price,
review quality and customer segment. Two ways to use it:

* ``similar_to``: "restaurants like this one" (item-to-item).
* ``recommend``: restaurants that match stated preferences (cuisines, budget, minimum rating).
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

UNCLUSTERED = "Not clustered (no reviews yet)"
NEUTRAL = 0.5  # similarity value used when information is missing


def split_cuisines(text: str) -> list[str]:
    """Split a comma separated cuisine string into lowercase tokens."""
    return [c.strip().lower() for c in str(text).split(",") if c.strip()]


@dataclass(frozen=True)
class SimilarityWeights:
    """How much each ingredient counts in restaurant-to-restaurant similarity."""

    cuisine: float = 0.50
    price: float = 0.25
    quality: float = 0.15
    segment: float = 0.10


@dataclass(frozen=True)
class PreferenceWeights:
    """How much each ingredient counts when ranking for stated preferences."""

    cuisine: float = 0.45
    quality: float = 0.40
    budget: float = 0.15


def build_item_table(features: pd.DataFrame, clusters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Combine the feature table with the cluster segments."""
    items = features.copy()
    if clusters is not None:
        items = items.merge(clusters[["name", "cluster_name"]], on="name", how="left")
    else:
        items["cluster_name"] = np.nan
    items["cluster_name"] = items["cluster_name"].fillna(UNCLUSTERED)
    return items


class ContentBasedRecommender:
    """Recommend restaurants from their content (cuisine, price, rating, segment)."""

    def __init__(
        self,
        similarity_weights: SimilarityWeights | None = None,
        preference_weights: PreferenceWeights | None = None,
        prior_reviews: int = 20,
    ):
        self.similarity_weights = similarity_weights or SimilarityWeights()
        self.preference_weights = preference_weights or PreferenceWeights()
        self.prior_reviews = prior_reviews  # strength of the pull towards the average rating

    # ------------------------------------------------------------------ fitting
    def fit(self, items: pd.DataFrame) -> "ContentBasedRecommender":
        """Learn cuisine weights and pre-compute restaurant-to-restaurant similarity."""
        self.items_ = items.reset_index(drop=True).copy()
        data = self.items_

        # Cuisine vectors: TF-IDF gives rare cuisines more weight than very common ones
        self.vectorizer_ = TfidfVectorizer(tokenizer=split_cuisines, token_pattern=None, lowercase=False)
        self.cuisine_matrix_ = self.vectorizer_.fit_transform(data["cuisines"])
        self.known_cuisines_ = sorted(self.vectorizer_.vocabulary_)
        self.cuisine_sets_ = [set(split_cuisines(text)) for text in data["cuisines"]]

        # Rating shrunk towards the overall mean, so a few reviews cannot give an extreme score
        self.global_mean_ = float(data.loc[data["has_reviews"], "avg_rating"].mean())
        reviews = data["review_count"].fillna(0)
        raw = data["avg_rating"].fillna(self.global_mean_)
        data["adjusted_rating"] = (reviews * raw + self.prior_reviews * self.global_mean_) / (
            reviews + self.prior_reviews
        )
        rated = data["adjusted_rating"][data["has_reviews"]]
        self._quality_range = float(rated.max() - rated.min())
        data["quality_score"] = ((data["adjusted_rating"] - rated.min()) / self._quality_range).clip(0, 1)

        self._similarity = self._build_similarity()
        self._name_index = {name.lower(): i for i, name in enumerate(data["name"])}
        return self

    def _build_similarity(self) -> np.ndarray:
        data, w = self.items_, self.similarity_weights

        cuisine = cosine_similarity(self.cuisine_matrix_)

        log_cost = data["log_cost"].to_numpy()
        price = 1 - np.abs(log_cost[:, None] - log_cost[None, :]) / (log_cost.max() - log_cost.min())

        rating = data["adjusted_rating"].to_numpy()
        has_rating = data["has_reviews"].to_numpy(dtype=bool)
        quality = 1 - np.abs(rating[:, None] - rating[None, :]) / self._quality_range
        quality_known = has_rating[:, None] & has_rating[None, :]

        segment = data["cluster_name"].to_numpy(dtype=object)
        segment_known = (segment != UNCLUSTERED)[:, None] & (segment != UNCLUSTERED)[None, :]
        same_segment = segment[:, None] == segment[None, :]

        # When an ingredient is unknown for a pair (for example no reviews), it counts as neutral (0.5):
        # a new restaurant is neither rewarded nor punished for missing information.
        quality = np.where(quality_known, quality, NEUTRAL)
        same_segment = np.where(segment_known, same_segment, NEUTRAL)
        total = w.cuisine + w.price + w.quality + w.segment
        similarity = (w.cuisine * cuisine + w.price * price + w.quality * quality + w.segment * same_segment) / total
        return np.clip(similarity, 0, 1)

    def similarity_matrix(self) -> pd.DataFrame:
        """Restaurant-to-restaurant similarity as a table (rows and columns are restaurant names)."""
        names = self.items_["name"]
        return pd.DataFrame(self._similarity, index=names, columns=names)

    # ------------------------------------------------------------ item-to-item
    def _find(self, name: str) -> int:
        key = name.strip().lower()
        if key not in self._name_index:
            close = difflib.get_close_matches(key, list(self._name_index), n=3, cutoff=0.5)
            hint = f" Did you mean: {[self.items_.loc[self._name_index[c], 'name'] for c in close]}?" if close else ""
            raise KeyError(f"Restaurant not found: {name!r}.{hint}")
        return self._name_index[key]

    def similar_to(self, name: str, top_n: int = 10) -> pd.DataFrame:
        """Restaurants most similar to the given restaurant (the restaurant itself is excluded)."""
        index = self._find(name)
        scores = self._similarity[index].copy()
        scores[index] = -1
        order = np.argsort(-scores)[:top_n]

        query_cuisines = set(split_cuisines(self.items_.loc[index, "cuisines"]))
        result = self.items_.iloc[order].copy()
        result["similarity"] = scores[order]
        result["shared_cuisines"] = result["cuisines"].apply(
            lambda text: ", ".join(sorted(query_cuisines & set(split_cuisines(text)))) or "none"
        )
        columns = ["name", "similarity", "shared_cuisines", "cost", "avg_rating", "cluster_name", "link"]
        return result[columns].reset_index(drop=True)

    # --------------------------------------------------------------- preferences
    def recommend(
        self,
        cuisines: list[str] | None = None,
        budget_max: float | None = None,
        budget_min: float | None = None,
        min_rating: float | None = None,
        serves_late: bool = False,
        in_collection: bool = False,
        include_unrated: bool = False,
        budget_tolerance: float = 0.0,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Rank restaurants for stated preferences.

        budget_tolerance=0.2 allows restaurants up to 20% above budget_max, with a lower score.
        min_rating is a hard filter on the average rating. Restaurants without reviews have no
        rating, so they are left out when min_rating is set, unless include_unrated=True.
        Without min_rating they appear normally and are marked "No reviews yet".
        """
        data = self.items_
        mask = np.ones(len(data), dtype=bool)
        if budget_max is not None:
            mask &= (data["cost"] <= budget_max * (1 + budget_tolerance)).to_numpy()
        if budget_min is not None:
            mask &= (data["cost"] >= budget_min).to_numpy()
        if min_rating is not None:
            passes = (data["avg_rating"] >= min_rating) | (~data["has_reviews"] & include_unrated)
            mask &= passes.to_numpy()
        if serves_late:
            mask &= ((data["serves_late"] == 1) | (data["is_24_hours"] == 1)).to_numpy()
        if in_collection:
            mask &= (data["has_collection"] == 1).to_numpy()

        # Cuisine match: the share of the requested cuisines that the restaurant serves
        wanted = [c.strip().lower() for c in (cuisines or []) if c.strip()]
        unknown = [c for c in wanted if c not in self.known_cuisines_]
        if unknown:
            close = {c: difflib.get_close_matches(c, self.known_cuisines_, n=2, cutoff=0.5) for c in unknown}
            raise ValueError(f"Unknown cuisines: {unknown}. Close matches: {close}")
        if wanted:
            cuisine_score = np.array([len(set(wanted) & served) / len(wanted) for served in self.cuisine_sets_])
        else:
            cuisine_score = np.zeros(len(data))

        # Budget fit: 1 inside the budget, falling to 0 at the end of the tolerance range
        if budget_max is not None and budget_tolerance > 0:
            overshoot = (data["cost"] - budget_max).clip(lower=0) / (budget_max * budget_tolerance)
            budget_score = (1 - overshoot).clip(0, 1).to_numpy()
        else:
            budget_score = np.ones(len(data))

        w = self.preference_weights
        quality_score = data["quality_score"].to_numpy()
        if wanted:
            score = (w.cuisine * cuisine_score + w.quality * quality_score + w.budget * budget_score) / (
                w.cuisine + w.quality + w.budget
            )
        else:
            score = (w.quality * quality_score + w.budget * budget_score) / (w.quality + w.budget)

        result = data.assign(score=score, cuisine_match=cuisine_score)[mask]
        result = result.sort_values(["score", "adjusted_rating"], ascending=False).head(top_n).copy()
        if wanted:
            result["matched_cuisines"] = result["cuisines"].apply(
                lambda text: ", ".join(sorted(set(wanted) & set(split_cuisines(text)))) or "none"
            )
        else:
            result["matched_cuisines"] = "-"
        result["note"] = np.where(result["has_reviews"], "", "No reviews yet")
        columns = ["name", "score", "matched_cuisines", "cost", "avg_rating", "cluster_name", "note", "link"]
        return result[columns].reset_index(drop=True)
