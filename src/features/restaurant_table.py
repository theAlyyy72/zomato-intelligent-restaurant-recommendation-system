"""Build restaurant-level tables from the cleaned restaurant and review data."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Cost buckets (per person, in rupees) used in analysis and later as a feature
COST_BINS = [0, 500, 1000, 1500, np.inf]
COST_LABELS = ["<=500", "501-1000", "1001-1500", ">1500"]


def aggregate_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Summarize the review table into one row per restaurant."""
    grouped = reviews.groupby("restaurant")
    stats = pd.DataFrame(
        {
            "review_count": grouped.size(),
            "avg_rating": grouped["rating"].mean(),
            "rating_std": grouped["rating"].std(),
            "pct_extreme_rating": grouped["rating"].apply(lambda s: s.isin([1, 5]).mean()),
            "pct_five_star": grouped["rating"].apply(lambda s: (s == 5).mean()),
            "pct_low_rating": grouped["rating"].apply(lambda s: (s <= 2).mean()),
            "avg_review_words": grouped["review_word_count"].mean(),
            "pct_with_pictures": grouped["pictures"].apply(lambda s: (s > 0).mean()),
            "avg_reviewer_followers": grouped["reviewer_followers"].mean(),
            "avg_reviewer_reviews": grouped["reviewer_total_reviews"].mean(),
            "pct_experienced_reviewers": grouped["reviewer_total_reviews"].apply(
                lambda s: (s > 25).mean()
            ),
            "rating_std": grouped["rating"].std(),
            "pct_extreme_rating": grouped["rating"].apply(lambda s: s.isin([1.0, 5.0]).mean()),
            "pct_experienced_reviewers": grouped["reviewer_total_reviews"].apply(
                lambda s: (s > 25).mean()
            ),
        }
    )
    return stats.reset_index().rename(columns={"restaurant": "name"})


def build_restaurant_table(
    restaurants: pd.DataFrame, reviews: pd.DataFrame
) -> pd.DataFrame:
    """Join restaurant metadata with review statistics.

    Restaurants without reviews are kept; their review statistics are NaN.
    """
    table = restaurants.merge(aggregate_reviews(reviews), on="name", how="left")
    table["cost_bucket"] = pd.cut(table["cost"], bins=COST_BINS, labels=COST_LABELS)
    table["has_collection"] = table["collection_count"] > 0
    table["has_reviews"] = table["review_count"].notna()
    return table


def explode_cuisines(table: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (restaurant, cuisine) pair."""
    out = table.assign(cuisine=table["cuisines"].str.split(",")).explode("cuisine")
    out["cuisine"] = out["cuisine"].str.strip()
    return out[out["cuisine"] != ""].reset_index(drop=True)
