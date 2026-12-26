"""Train the models used by the API and save them with joblib.

Usage (from the project root):
    python -m src.models.train

The artifacts get their own file names (api_*.joblib) so that they never clash with
the files that the notebooks save in the same folder.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from src.data.loader import PROCESSED_DIR, PROJECT_ROOT, load_clean_reviews
from src.models.rating import build_restaurant_models, build_review_rating_model, restaurant_feature_columns
from src.models.sentiment import build_sentiment_pipeline, rating_to_sentiment

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILES = {
    "sentiment": "api_sentiment.joblib",
    "review_rating": "api_review_rating.joblib",
    "restaurant_rating": "api_restaurant_rating.joblib",
}


def train_all(data_dir: Path | None = None, models_dir: Path | None = None) -> dict[str, Path]:
    """Fit the three models on all available data and save them. Returns the file paths."""
    data_dir = Path(data_dir or PROCESSED_DIR)
    models_dir = Path(models_dir or DEFAULT_MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)

    reviews = load_clean_reviews(data_dir / "cleaned_reviews.csv")
    reviews = reviews[reviews["has_text"]].reset_index(drop=True)
    features = pd.read_csv(data_dir / "restaurant_features.csv")
    rated = features[features["has_reviews"]].reset_index(drop=True)

    # Review sentiment (negative / neutral / positive) and review star rating from the text
    sentiment = build_sentiment_pipeline(C=1.0).fit(reviews["review"], rating_to_sentiment(reviews["rating"]))
    review_rating = build_review_rating_model(alpha=1.0).fit(reviews["review"], reviews["rating"])

    # Expected rating of a restaurant from its attributes only
    columns = restaurant_feature_columns(rated)
    restaurant_rating = build_restaurant_models()["Ridge regression"].fit(rated[columns], rated["avg_rating"])

    artifacts = {
        "sentiment": sentiment,
        "review_rating": review_rating,
        "restaurant_rating": {"model": restaurant_rating, "features": columns},
    }
    paths = {}
    for name, artifact in artifacts.items():
        paths[name] = models_dir / MODEL_FILES[name]
        joblib.dump(artifact, paths[name])
        logger.info("Saved %s", paths[name])
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_all()
