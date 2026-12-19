"""Helpers for loading the raw and processed Zomato datasets."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Project root = two levels above this file (src/data/loader.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_RESTAURANTS_FILE = "restaurants.csv"
RAW_REVIEWS_FILE = "reviews.csv"
CLEAN_RESTAURANTS_FILE = "cleaned_restaurants.csv"
CLEAN_REVIEWS_FILE = "cleaned_reviews.csv"


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV file and raise a clear error if it does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"Expected data file was not found: {path}")
    return pd.read_csv(path, **kwargs)


def load_raw_restaurants(path: Path | None = None) -> pd.DataFrame:
    """Load the untouched restaurant metadata file."""
    return _read_csv(path or RAW_DIR / RAW_RESTAURANTS_FILE)


def load_raw_reviews(path: Path | None = None) -> pd.DataFrame:
    """Load the untouched reviews file."""
    return _read_csv(path or RAW_DIR / RAW_REVIEWS_FILE)


def load_clean_restaurants(path: Path | None = None) -> pd.DataFrame:
    """Load the cleaned restaurant file produced by the cleaning step."""
    df = _read_csv(path or PROCESSED_DIR / CLEAN_RESTAURANTS_FILE)
    # Empty strings are written as blanks in CSV, so restore them on load
    df["collections"] = df["collections"].fillna("")
    return df


def load_clean_reviews(path: Path | None = None) -> pd.DataFrame:
    """Load the cleaned reviews file (the time column is parsed as datetime)."""
    df = _read_csv(path or PROCESSED_DIR / CLEAN_REVIEWS_FILE, parse_dates=["time"])
    # Reviews without text are stored as blanks in CSV; restore empty strings
    df["review"] = df["review"].fillna("")
    return df
