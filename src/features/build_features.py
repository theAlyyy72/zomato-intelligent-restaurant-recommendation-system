"""Create the restaurant-level feature table used by clustering, the
recommender and the rating prediction model."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.features.restaurant_table import COST_BINS, explode_cuisines

MIN_RESTAURANTS_PER_CUISINE = 5
# "to 12 midnight", "to midnight" or a closing time between 1 AM and 4 AM
_LATE_CLOSING = r"to\s*(?:12\s*midnight|midnight|[1-4](?::\d\d)?\s*am)"

# Features that describe the restaurant itself (safe to predict the rating)
ATTRIBUTE_FEATURES = [
    "cost", "log_cost", "cost_bucket_code", "cuisine_count", "collection_count",
    "has_collection", "is_24_hours", "serves_late",
]
# Features computed from the reviews (useful for clustering and recommendations,
# but they contain the rating, so they must not be used to predict it)
REVIEW_FEATURES = [
    "review_count", "avg_rating", "rating_std", "pct_five_star", "pct_low_rating",
    "pct_extreme_rating", "avg_review_words", "pct_with_pictures",
    "avg_reviewer_followers", "avg_reviewer_reviews", "pct_experienced_reviewers",
    "sentiment_score", "pct_predicted_negative",
]


def _slug(text: str) -> str:
    """Turn a cuisine name into a safe column suffix."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def aggregate_sentiment(review_sentiment: pd.DataFrame) -> pd.DataFrame:
    """Summarize review-level sentiment predictions per restaurant."""
    data = review_sentiment.assign(score=review_sentiment["p_positive"] - review_sentiment["p_negative"])
    grouped = data.groupby("restaurant")
    out = pd.DataFrame(
        {
            "sentiment_score": grouped["score"].mean(),
            "pct_predicted_negative": grouped["predicted_sentiment"].apply(
                lambda s: (s == "negative").mean()
            ),
        }
    )
    return out.reset_index().rename(columns={"restaurant": "name"})


def cuisine_feature_columns(features: pd.DataFrame) -> list[str]:
    """Names of the one-hot cuisine columns (excludes cuisine_count)."""
    return [c for c in features.columns if c.startswith("cuisine_") and c != "cuisine_count"]


def engineer_restaurant_features(
    table: pd.DataFrame,
    review_sentiment: pd.DataFrame | None = None,
    min_restaurants_per_cuisine: int = MIN_RESTAURANTS_PER_CUISINE,
) -> pd.DataFrame:
    """Add encoded and engineered columns to the restaurant table."""
    out = table.copy()

    # Numeric transformations and encodings
    out["log_cost"] = np.log1p(out["cost"])  # reduces the right skew of cost
    out["cost_bucket_code"] = out["cost_bucket"].cat.codes  # ordinal: 0 = cheapest
    out["has_collection"] = out["has_collection"].astype(int)

    # Opening hours
    timings = out["timings"].str.lower()
    out["is_24_hours"] = timings.str.contains("24 hours").astype(int)
    out["serves_late"] = timings.str.contains(_LATE_CLOSING, regex=True).astype(int)

    # One-hot flags for cuisines that at least N restaurants serve
    cuisines = explode_cuisines(out)
    counts = cuisines.groupby("cuisine")["name"].nunique()
    frequent = counts[counts >= min_restaurants_per_cuisine].index
    flags = pd.crosstab(cuisines["name"], cuisines["cuisine"]).reindex(columns=frequent, fill_value=0)
    flags = flags.clip(upper=1)
    flags.columns = [f"cuisine_{_slug(c)}" for c in flags.columns]
    out = out.merge(flags, left_on="name", right_index=True, how="left")
    flag_columns = list(flags.columns)
    out[flag_columns] = out[flag_columns].fillna(0).astype(int)

    # Sentiment summary from review text
    if review_sentiment is not None:
        out = out.merge(aggregate_sentiment(review_sentiment), on="name", how="left")
    return out


def build_attribute_row(
    feature_columns: list[str],
    cost: float,
    cuisines: list[str],
    collection_count: int = 0,
    serves_late: bool = False,
    is_24_hours: bool = False,
) -> pd.DataFrame:
    """One-row feature table for a restaurant that is not in the data (for example a new restaurant).

    The columns and their order are those used to train the rating model.
    """
    row = dict.fromkeys(feature_columns, 0)
    row.update(
        {
            "cost": float(cost),
            "log_cost": float(np.log1p(cost)),
            "cost_bucket_code": int(pd.cut([cost], bins=COST_BINS, labels=False)[0]),
            "cuisine_count": len(cuisines),
            "collection_count": int(collection_count),
            "has_collection": int(collection_count > 0),
            "is_24_hours": int(is_24_hours),
            "serves_late": int(serves_late),
        }
    )
    for cuisine in cuisines:
        column = f"cuisine_{_slug(cuisine)}"
        if column in row:  # cuisines that are too rare to have their own flag only count in cuisine_count
            row[column] = 1
    return pd.DataFrame([row], columns=list(feature_columns))
