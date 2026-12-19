"""Unit tests for text cleaning, sentiment labels and feature engineering."""
import pandas as pd

from src.features.build_features import (
    ATTRIBUTE_FEATURES,
    cuisine_feature_columns,
    engineer_restaurant_features,
)
from src.features.restaurant_table import build_restaurant_table
from src.features.text import STOP_WORDS, clean_text
from src.models.sentiment import (
    build_sentiment_pipeline,
    out_of_fold_sentiment,
    rating_to_sentiment,
)


def test_clean_text_normalises_and_keeps_emoji():
    cleaned = clean_text("Didn't like it!! 10/10 http://x.com \u2764\ufe0f")
    assert "http" not in cleaned
    assert "10" not in cleaned
    assert "did not like it" in cleaned
    assert "\u2764" in cleaned


def test_negations_are_not_stop_words():
    assert "not" not in STOP_WORDS and "never" not in STOP_WORDS
    assert "the" in STOP_WORDS


def test_rating_to_sentiment_thresholds():
    labels = rating_to_sentiment(pd.Series([1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]))
    assert labels.tolist() == [
        "negative", "negative", "neutral", "neutral", "neutral", "positive", "positive"
    ]


def _toy_reviews(n_restaurants: int = 10) -> pd.DataFrame:
    rows = []
    for r in range(n_restaurants):
        for _ in range(3):
            rows.append((f"R{r}", "excellent tasty food great service", 5.0))
            rows.append((f"R{r}", "terrible cold food awful rude staff", 1.0))
            rows.append((f"R{r}", "average okay place nothing special", 3.0))
    return pd.DataFrame(rows, columns=["restaurant", "review", "rating"])


def test_sentiment_pipeline_learns_simple_patterns():
    reviews = _toy_reviews()
    model = build_sentiment_pipeline().fit(reviews["review"], rating_to_sentiment(reviews["rating"]))
    assert model.predict(["excellent tasty food"])[0] == "positive"
    assert model.predict(["awful rude staff"])[0] == "negative"


def test_out_of_fold_sentiment_returns_probabilities_for_every_review():
    reviews = _toy_reviews()
    out = out_of_fold_sentiment(reviews, n_splits=5)
    assert len(out) == len(reviews)
    assert (out[["p_negative", "p_neutral", "p_positive"]].sum(axis=1).round(6) == 1.0).all()
    accuracy = (out["predicted_sentiment"] == rating_to_sentiment(reviews["rating"])).mean()
    assert accuracy > 0.9


def test_engineer_restaurant_features_creates_encoded_columns():
    restaurants = pd.DataFrame(
        {
            "name": ["A", "B"],
            "cost": [400.0, 1600.0],
            "collection_count": [0, 2],
            "cuisines": ["Chinese, Biryani", "Chinese"],
            "cuisine_count": [2, 1],
            "timings": ["12 Noon to 12 Midnight (Mon-Sun)", "24 Hours"],
        }
    )
    reviews = pd.DataFrame(
        {
            "restaurant": ["A", "B"], "rating": [5.0, 3.0], "review_word_count": [10, 5],
            "pictures": [0, 1], "reviewer_followers": [1, 2], "reviewer_total_reviews": [3, 40],
        }
    )
    table = build_restaurant_table(restaurants, reviews)
    features = engineer_restaurant_features(table, min_restaurants_per_cuisine=1)
    assert features["serves_late"].tolist() == [1, 0]
    assert features["is_24_hours"].tolist() == [0, 1]
    assert features["cost_bucket_code"].tolist() == [0, 3]
    assert features["has_collection"].tolist() == [0, 1]
    assert set(cuisine_feature_columns(features)) == {"cuisine_chinese", "cuisine_biryani"}
    assert features.loc[0, "cuisine_biryani"] == 1 and features.loc[1, "cuisine_biryani"] == 0
    assert all(column in features.columns for column in ATTRIBUTE_FEATURES)
