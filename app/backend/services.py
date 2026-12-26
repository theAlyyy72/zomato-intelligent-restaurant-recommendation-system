"""Application logic behind the API (no web framework code in this file)."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.loader import PROCESSED_DIR
from src.features.build_features import build_attribute_row
from src.models.sentiment import LABELS
from src.models.train import DEFAULT_MODELS_DIR, MODEL_FILES, train_all
from src.recommendation.content_based import UNCLUSTERED, ContentBasedRecommender, build_item_table, split_cuisines

logger = logging.getLogger(__name__)

SEGMENT_DESCRIPTIONS = {
    "Budget quick bites": "Low prices, the lowest ratings and the most unhappy reviews; mostly North Indian, Chinese and Biryani.",
    "Engaged mid-range spots": "Mid-range prices, the most engaged reviewers (long reviews, many photos, experienced reviewers).",
    "Featured top performers": "The highest ratings, always in Zomato collections, broad menus.",
}
LIST_COLUMNS = ["name", "cost", "cuisines", "avg_rating", "review_count", "segment", "link", "serves_late", "has_collection"]


def _clean_records(frame: pd.DataFrame) -> list[dict]:
    """Rows as plain Python dictionaries: numpy numbers become Python numbers and NaN becomes None."""
    objects = frame.astype(object).where(frame.notna(), None)
    return objects.to_dict("records")


class AppService:
    """Loads the data and the models once and answers all API questions."""

    def __init__(self, data_dir: Path | str | None = None, models_dir: Path | str | None = None):
        self.data_dir = Path(data_dir or os.environ.get("ZOMATO_DATA_DIR", PROCESSED_DIR))
        self.models_dir = Path(models_dir or os.environ.get("ZOMATO_MODELS_DIR", DEFAULT_MODELS_DIR))
        self._load_data()
        self._load_models()

    # ------------------------------------------------------------------- loading
    def _load_data(self) -> None:
        features = pd.read_csv(self.data_dir / "restaurant_features.csv")
        clusters = pd.read_csv(self.data_dir / "restaurant_clusters.csv")
        items = build_item_table(features, clusters)
        self.recommender = ContentBasedRecommender().fit(items)
        catalogue = self.recommender.items_.copy()
        catalogue["segment"] = catalogue["cluster_name"]
        catalogue["review_count"] = catalogue["review_count"].fillna(0).astype(int)
        catalogue["serves_late"] = (catalogue["serves_late"] == 1) | (catalogue["is_24_hours"] == 1)
        catalogue["has_collection"] = catalogue["has_collection"] == 1
        catalogue["avg_rating"] = catalogue["avg_rating"].round(2)
        self.catalogue = catalogue
        self._index = {name.lower(): i for i, name in enumerate(catalogue["name"])}

    def _load_models(self) -> None:
        """Load the saved models; train and save them when they are missing or cannot be loaded."""
        try:
            self._read_artifacts()
        except Exception as error:  # missing file, or a file written by another library version
            logger.warning("Models could not be loaded (%s: %s); training them now.", type(error).__name__, error)
            train_all(self.data_dir, self.models_dir)
            self._read_artifacts()

    def _read_artifacts(self) -> None:
        loaded = {name: joblib.load(self.models_dir / file) for name, file in MODEL_FILES.items()}
        self.sentiment_model = loaded["sentiment"]
        self.review_rating_model = loaded["review_rating"]
        self.restaurant_rating_model = loaded["restaurant_rating"]["model"]
        self.restaurant_rating_features = loaded["restaurant_rating"]["features"]

    # ------------------------------------------------------------------- queries
    def health(self) -> dict:
        return {
            "status": "ok",
            "restaurants": len(self.catalogue),
            "models": {"sentiment": True, "review_rating": True, "restaurant_rating": True},
        }

    def cuisines(self) -> list[str]:
        return list(self.recommender.known_cuisines_)

    def segments(self) -> list[dict]:
        rated = self.catalogue[self.catalogue["has_reviews"]]
        grouped = rated.groupby("segment").agg(
            restaurants=("name", "size"), avg_cost=("cost", "mean"), avg_rating=("avg_rating", "mean"),
            share_low_rating=("pct_low_rating", "mean"),
        )
        grouped = grouped.sort_values("avg_cost").reset_index().round(2)
        grouped["name"] = grouped["segment"]
        grouped["description"] = grouped["name"].map(SEGMENT_DESCRIPTIONS).fillna("")
        return _clean_records(grouped[["name", "restaurants", "avg_cost", "avg_rating", "share_low_rating", "description"]])

    def list_restaurants(
        self, search: str | None = None, cuisine: str | None = None, min_rating: float | None = None,
        max_cost: float | None = None, segment: str | None = None, sort_by: str = "rating",
        limit: int = 50, offset: int = 0,
    ) -> tuple[int, list[dict]]:
        data = self.catalogue
        mask = np.ones(len(data), dtype=bool)
        if search:
            mask &= data["name"].str.contains(search, case=False, regex=False).to_numpy()
        if cuisine:
            wanted = cuisine.strip().lower()
            mask &= np.array([wanted in served for served in self.recommender.cuisine_sets_])
        if min_rating is not None:
            mask &= (data["avg_rating"] >= min_rating).to_numpy()
        if max_cost is not None:
            mask &= (data["cost"] <= max_cost).to_numpy()
        if segment:
            mask &= (data["segment"].str.lower() == segment.strip().lower()).to_numpy()

        selected = data[mask]
        if sort_by == "cost":
            selected = selected.sort_values(["cost", "name"])
        elif sort_by == "name":
            selected = selected.sort_values("name")
        else:  # best rated first; restaurants without reviews last
            selected = selected.sort_values(["avg_rating", "name"], ascending=[False, True], na_position="last")
        page = selected.iloc[offset: offset + limit]
        return len(selected), _clean_records(page[LIST_COLUMNS])

    def get_restaurant(self, name: str) -> dict:
        index = self._index.get(name.strip().lower())
        if index is None:
            self.recommender.similar_to(name, 1)  # raises KeyError with a "did you mean" hint
        row = self.catalogue.iloc[[index]]
        columns = LIST_COLUMNS + ["timings", "collections", "sentiment_score", "pct_low_rating"]
        record = _clean_records(row[columns])[0]
        record["collections"] = record["collections"] or ""
        for key in ("sentiment_score", "pct_low_rating"):
            if record[key] is not None:
                record[key] = round(float(record[key]), 3)
        return record

    def similar(self, name: str, top_n: int = 10) -> list[dict]:
        result = self.recommender.similar_to(name, top_n)
        result["similarity"] = result["similarity"].round(3)
        result = result.rename(columns={"cluster_name": "segment"})
        return _clean_records(result)

    def recommend(self, preferences: dict) -> list[dict]:
        result = self.recommender.recommend(**preferences)
        result["score"] = result["score"].round(3)
        result = result.rename(columns={"cluster_name": "segment"})
        return _clean_records(result)

    # --------------------------------------------------------------- predictions
    def analyze_review(self, text: str) -> dict:
        probabilities = self.sentiment_model.predict_proba([text])[0]
        classes = list(self.sentiment_model.named_steps["classifier"].classes_)
        by_label = {label: round(float(probabilities[classes.index(label)]), 3) for label in LABELS}
        rating = float(np.clip(self.review_rating_model.predict([text])[0], 1, 5))
        return {"sentiment": max(by_label, key=by_label.get), "probabilities": by_label, "estimated_rating": round(rating, 2)}

    def expected_rating(self, cost: float, cuisines: list[str], collection_count: int = 0,
                        serves_late: bool = False, is_24_hours: bool = False) -> dict:
        wanted = [c.strip().lower() for c in cuisines if c.strip()]
        unknown = [c for c in wanted if c not in self.recommender.known_cuisines_]
        if unknown:
            raise ValueError(f"Unknown cuisines: {unknown}")
        row = build_attribute_row(self.restaurant_rating_features, cost, wanted, collection_count, serves_late, is_24_hours)
        expected = float(np.clip(self.restaurant_rating_model.predict(row)[0], 1, 5))
        return {
            "expected_rating": round(expected, 2),
            "note": "Estimated from price, cuisines and collections only. Attributes explain a small part of a restaurant's rating, "
                    "so treat this as a neutral starting point that real reviews will replace.",
        }
