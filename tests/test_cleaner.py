"""Unit tests for the cleaning functions."""
import numpy as np
import pandas as pd

from src.data.cleaner import (
    clean_cost,
    clean_rating,
    clean_restaurants,
    clean_reviews,
    parse_reviewer_metadata,
)


def test_clean_cost_removes_thousands_separator():
    result = clean_cost(pd.Series(["800", "1,300"]))
    assert result.tolist() == [800.0, 1300.0]


def test_clean_rating_handles_like_and_half_ratings():
    result = clean_rating(pd.Series(["5", "4.5", "Like", "9"]))
    assert result.iloc[0] == 5.0
    assert result.iloc[1] == 4.5
    assert np.isnan(result.iloc[2])  # non numeric value
    assert np.isnan(result.iloc[3])  # outside the 1 to 5 range


def test_parse_reviewer_metadata_variants():
    meta = pd.Series(
        ["96 Reviews , 1069 Followers", "2 Reviews", "1 Review , 1 Follower",
         "3 Posts , 4 Followers", None]
    )
    out = parse_reviewer_metadata(meta)
    assert out["reviewer_total_reviews"].tolist()[:4] == [96, 2, 1, 3]
    assert out["reviewer_followers"].tolist()[:4] == [1069, 0, 1, 4]
    assert out.iloc[4].isna().all()


def test_clean_restaurants_adds_summary_columns():
    raw = pd.DataFrame(
        {
            "Name": [" A "],
            "Links": ["x"],
            "Cost": ["1,200"],
            "Collections": [None],
            "Cuisines": ["Chinese, Biryani"],
            "Timings": [None],
        }
    )
    out = clean_restaurants(raw)
    assert out.loc[0, "name"] == "A"
    assert out.loc[0, "cost"] == 1200.0
    assert out.loc[0, "collection_count"] == 0
    assert out.loc[0, "cuisine_count"] == 2
    assert out.loc[0, "primary_cuisine"] == "Chinese"
    assert out.loc[0, "timings"] == "Not available"


def test_clean_reviews_drops_invalid_rows_and_flags_missing_text():
    raw = pd.DataFrame(
        {
            "Restaurant": ["A", "A", "A", "A"],
            "Reviewer": ["u1", "u2", "u3", None],
            "Review": ["Great", None, "Nice", None],
            "Rating": ["5", "4", "Like", None],
            "Metadata": ["1 Review , 2 Followers"] * 3 + [None],
            "Time": ["5/25/2019 15:54"] * 3 + [None],
            "Pictures": [0, 0, 0, 0],
        }
    )
    out = clean_reviews(raw)
    assert len(out) == 2  # the 'Like' row and the empty row are dropped
    assert out["has_text"].tolist() == [True, False]
    assert out["rating"].tolist() == [5.0, 4.0]
    assert out["time"].notna().all()
