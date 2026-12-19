"""Unit tests for the restaurant table builders."""
import pandas as pd

from src.features.restaurant_table import (
    aggregate_reviews,
    build_restaurant_table,
    explode_cuisines,
)


def _sample_reviews() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "restaurant": ["A", "A", "B"],
            "rating": [5.0, 1.0, 4.0],
            "review_word_count": [10, 30, 20],
            "pictures": [0, 2, 0],
            "reviewer_followers": [1, 3, 5],
            "reviewer_total_reviews": [2, 4, 6],
        }
    )


def _sample_restaurants() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "cost": [400.0, 900.0, 1600.0],
            "collection_count": [0, 2, 1],
            "cuisines": ["Chinese, Biryani", "Italian", "Asian"],
        }
    )


def test_aggregate_reviews_one_row_per_restaurant():
    stats = aggregate_reviews(_sample_reviews()).set_index("name")
    assert stats.loc["A", "review_count"] == 2
    assert stats.loc["A", "avg_rating"] == 3.0
    assert stats.loc["A", "pct_five_star"] == 0.5
    assert stats.loc["A", "pct_low_rating"] == 0.5
    assert stats.loc["A", "pct_with_pictures"] == 0.5
    assert stats.loc["A", "pct_extreme_rating"] == 1.0  # a 5 and a 1
    assert stats.loc["B", "pct_extreme_rating"] == 0.0
    assert round(stats.loc["A", "rating_std"], 3) == 2.828
    assert stats.loc["A", "pct_experienced_reviewers"] == 0.0


def test_build_restaurant_table_keeps_restaurants_without_reviews():
    table = build_restaurant_table(_sample_restaurants(), _sample_reviews())
    assert len(table) == 3
    assert table.set_index("name").loc["C", "has_reviews"] == False  # noqa: E712
    assert table["cost_bucket"].astype(str).tolist() == ["<=500", "501-1000", ">1500"]
    assert table["has_collection"].tolist() == [False, True, True]


def test_explode_cuisines_creates_one_row_per_cuisine():
    table = build_restaurant_table(_sample_restaurants(), _sample_reviews())
    exploded = explode_cuisines(table)
    assert len(exploded) == 4
    assert set(exploded.loc[exploded["name"] == "A", "cuisine"]) == {"Chinese", "Biryani"}
