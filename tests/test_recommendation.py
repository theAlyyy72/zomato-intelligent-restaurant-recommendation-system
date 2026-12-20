"""Unit tests for the content-based recommender and its evaluation helper."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.recommendation import evaluate_item_lists, jaccard
from src.recommendation.content_based import ContentBasedRecommender, build_item_table


def _items() -> pd.DataFrame:
    rows = [
        # name, cost, cuisines, rating, reviews, segment, late
        ("Biryani House", 400, "Biryani, North Indian", 3.2, 100, "Budget", 0),
        ("Biryani Palace", 500, "Biryani, North Indian", 3.4, 100, "Budget", 0),
        ("Pasta Corner", 1500, "Italian, Continental", 4.5, 100, "Top", 1),
        ("Pizza Villa", 1400, "Italian, Fast Food", 4.2, 100, "Top", 0),
        ("Chai Stop", 200, "Beverages", 3.0, 100, "Budget", 0),
        ("Brand New Cafe", 600, "Biryani, North Indian", np.nan, 0, np.nan, 0),
    ]
    df = pd.DataFrame(rows, columns=["name", "cost", "cuisines", "avg_rating", "review_count", "cluster_name", "serves_late"])
    df["log_cost"] = np.log1p(df["cost"])
    df["has_reviews"] = df["review_count"] > 0
    df["cost_bucket_code"] = pd.cut(df["cost"], [0, 500, 1000, 1500, np.inf], labels=False)
    df["is_24_hours"] = 0
    df["has_collection"] = [0, 0, 1, 1, 0, 0]
    df["link"] = "https://example.com"
    return build_item_table(df)


def _fit() -> ContentBasedRecommender:
    return ContentBasedRecommender().fit(_items())


def test_similar_to_excludes_itself_and_finds_the_closest_restaurant():
    result = _fit().similar_to("Biryani House", top_n=3)
    assert "Biryani House" not in result["name"].tolist()
    assert result.loc[0, "name"] in {"Biryani Palace", "Brand New Cafe"}
    assert result["similarity"].is_monotonic_decreasing
    assert result["similarity"].between(0, 1).all()


def test_similar_to_works_for_a_restaurant_without_reviews():
    result = _fit().similar_to("brand new cafe", top_n=2)  # also checks case-insensitive names
    assert result.loc[0, "name"] in {"Biryani House", "Biryani Palace"}


def test_similar_to_unknown_name_suggests_close_matches():
    with pytest.raises(KeyError, match="Did you mean"):
        _fit().similar_to("Biryani Hous")


def test_recommend_respects_budget_and_rating_filters():
    result = _fit().recommend(cuisines=["italian"], budget_max=1450, min_rating=4.0)
    assert result["name"].tolist() == ["Pizza Villa"]


def test_recommend_ranks_matching_cuisine_first():
    result = _fit().recommend(cuisines=["biryani"], top_n=3)
    assert result.loc[0, "matched_cuisines"] == "biryani"
    assert set(result["name"][:2]) <= {"Biryani House", "Biryani Palace", "Brand New Cafe"}


def test_recommend_marks_unrated_restaurants():
    result = _fit().recommend(cuisines=["biryani"], top_n=5)
    note = result.set_index("name").loc["Brand New Cafe", "note"]
    assert note == "No reviews yet"


def test_recommend_unknown_cuisine_raises_with_hint():
    with pytest.raises(ValueError, match="Unknown cuisines"):
        _fit().recommend(cuisines=["biryanni"])


def test_recommend_without_cuisines_ranks_by_quality():
    result = _fit().recommend(top_n=2)
    assert result.loc[0, "name"] == "Pasta Corner"


def test_recommend_late_night_filter():
    result = _fit().recommend(serves_late=True)
    assert result["name"].tolist() == ["Pasta Corner"]


def test_jaccard_and_evaluation_metrics():
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    model = _fit()
    items = model.items_
    metrics = evaluate_item_lists(
        items, lambda name: model.similar_to(name, 2)["name"].tolist(), items["name"].tolist()
    )
    assert 0 <= metrics["cuisine_overlap"] <= 1
    assert metrics["catalogue_coverage"] > 0.5
