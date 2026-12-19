"""Build the cleaned datasets from the raw files.

Usage (from the project root):
    python -m src.data.make_dataset
"""
from __future__ import annotations

import logging

import pandas as pd

from src.data.cleaner import clean_restaurants, clean_reviews
from src.data.loader import (
    CLEAN_RESTAURANTS_FILE,
    CLEAN_REVIEWS_FILE,
    PROCESSED_DIR,
    load_raw_restaurants,
    load_raw_reviews,
)

logger = logging.getLogger(__name__)


def build_processed_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean both raw files and save them to data/processed/."""
    restaurants = clean_restaurants(load_raw_restaurants())
    reviews = clean_reviews(load_raw_reviews())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    restaurants.to_csv(PROCESSED_DIR / CLEAN_RESTAURANTS_FILE, index=False)
    reviews.to_csv(PROCESSED_DIR / CLEAN_REVIEWS_FILE, index=False)
    logger.info("Saved %d restaurants and %d reviews", len(restaurants), len(reviews))
    return restaurants, reviews


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_processed_datasets()
