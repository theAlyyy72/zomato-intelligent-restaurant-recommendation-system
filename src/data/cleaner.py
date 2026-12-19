"""Cleaning functions for the Zomato restaurant and review datasets.

Every function takes a DataFrame and returns a new one, so the raw data is
never modified in place.
"""
from __future__ import annotations

import pandas as pd

# Reviewer metadata looks like "96 Reviews , 1069 Followers" or "2 Reviews".
# A few rows use "Posts" instead of "Reviews", which is treated the same way.
_REVIEWS_PATTERN = r"([\d,]+)\s*(?:Reviews?|Posts?)"
_FOLLOWERS_PATTERN = r"([\d,]+)\s*Followers?"

MIN_RATING, MAX_RATING = 1.0, 5.0
REVIEW_TIME_FORMAT = "%m/%d/%Y %H:%M"


def clean_cost(series: pd.Series) -> pd.Series:
    """Convert cost text such as '1,300' into a float."""
    text = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


def clean_rating(series: pd.Series) -> pd.Series:
    """Convert rating text to float.

    Values that are not numbers (the single 'Like' value) and values outside
    the 1 to 5 range become NaN so that they can be handled explicitly.
    """
    rating = pd.to_numeric(series, errors="coerce")
    return rating.where(rating.between(MIN_RATING, MAX_RATING))


def parse_reviewer_metadata(series: pd.Series) -> pd.DataFrame:
    """Split reviewer metadata text into two numeric columns.

    A missing followers part means the reviewer has no followers, so it is 0.
    Rows with no metadata text at all stay NaN.
    """
    reviews = series.str.extract(_REVIEWS_PATTERN, expand=False)
    followers = series.str.extract(_FOLLOWERS_PATTERN, expand=False)

    def to_number(values: pd.Series) -> pd.Series:
        return pd.to_numeric(values.str.replace(",", "", regex=False), errors="coerce")

    out = pd.DataFrame(
        {
            "reviewer_total_reviews": to_number(reviews),
            "reviewer_followers": to_number(followers),
        }
    )
    # Metadata text exists but has no followers part -> zero followers
    has_metadata = series.notna()
    out.loc[has_metadata, "reviewer_followers"] = out.loc[
        has_metadata, "reviewer_followers"
    ].fillna(0)
    return out


def clean_restaurants(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the restaurant metadata table."""
    out = df.copy()
    out.columns = ["name", "link", "cost", "collections", "cuisines", "timings"]

    out["name"] = out["name"].str.strip()
    out["cost"] = clean_cost(out["cost"])

    # Collections are optional tags; an empty string means "no collection"
    out["collections"] = out["collections"].fillna("").str.strip()
    out["collection_count"] = out["collections"].apply(
        lambda text: len([c for c in text.split(",") if c.strip()])
    )

    # Cuisines are comma separated; keep the text and add simple summaries
    out["cuisines"] = out["cuisines"].fillna("").str.strip()
    cuisine_lists = out["cuisines"].apply(
        lambda text: [c.strip() for c in text.split(",") if c.strip()]
    )
    out["cuisine_count"] = cuisine_lists.str.len()
    out["primary_cuisine"] = cuisine_lists.str[0]

    out["timings"] = out["timings"].fillna("Not available").str.strip()
    return out


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the review table.

    Rows without a valid numeric rating are dropped because the rating is the
    main signal of the project. Reviews with a rating but no text are kept and
    flagged with has_text = False so that text models can skip them.
    """
    out = df.copy()
    out.columns = [
        "restaurant", "reviewer", "review", "rating", "metadata", "time", "pictures",
    ]

    out["restaurant"] = out["restaurant"].str.strip()
    out["rating"] = clean_rating(out["rating"])
    out["time"] = pd.to_datetime(
        out["time"], format=REVIEW_TIME_FORMAT, errors="coerce"
    )
    out = pd.concat([out, parse_reviewer_metadata(out["metadata"])], axis=1)

    out["review"] = out["review"].fillna("").str.strip()
    out["has_text"] = out["review"].str.len() > 0
    out["review_word_count"] = out["review"].str.split().str.len()

    # Drop rows without a usable rating, then exact duplicates
    out = out.dropna(subset=["rating"]).drop_duplicates()
    out = out.drop(columns=["metadata"]).reset_index(drop=True)

    # No missing values remain in these columns, so integer types are safe
    out[["reviewer_total_reviews", "reviewer_followers"]] = out[
        ["reviewer_total_reviews", "reviewer_followers"]
    ].astype(int)
    return out
