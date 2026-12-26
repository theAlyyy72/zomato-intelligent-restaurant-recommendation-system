"""Tests of the Streamlit app with a fake API (no server needed)."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.frontend.api_client import ApiClient, ApiError

APP_FILE = str(Path(__file__).resolve().parents[1] / "app" / "frontend" / "streamlit_app.py")
SEGMENTS = [{"name": "Budget quick bites", "restaurants": 46, "avg_cost": 525.0, "avg_rating": 3.36, "share_low_rating": 0.32, "description": "Cheap."}]
ROWS = [{"name": "Paradise", "cost": 800.0, "cuisines": "Biryani, North Indian", "avg_rating": 4.7, "review_count": 100,
         "segment": "Featured top performers", "link": "https://example.com/paradise", "serves_late": False, "has_collection": True}]
RECOMMENDATION = {"name": "Paradise", "score": 0.95, "matched_cuisines": "biryani", "cost": 800.0, "avg_rating": 4.7,
                  "segment": "Featured top performers", "note": "", "link": "https://example.com/paradise"}


@pytest.fixture
def fake_api(monkeypatch):
    """Replace every API call by canned answers; tests can override single methods."""
    st.cache_data.clear()
    st.cache_resource.clear()
    seen = {}

    def recommend(self, preferences):
        seen["preferences"] = preferences
        return [RECOMMENDATION]

    methods = {
        "health": lambda self: {"status": "ok", "restaurants": 105, "models": {}},
        "cuisines": lambda self: ["biryani", "north indian", "italian"],
        "segments": lambda self: SEGMENTS,
        "restaurants": lambda self, **params: {"total": 1, "items": ROWS},
        "restaurant": lambda self, name: {**ROWS[0], "timings": "", "collections": "", "sentiment_score": 0.5, "pct_low_rating": 0.1},
        "similar": lambda self, name, top_n=10: [{"name": "Olive Garden", "similarity": 0.8, "shared_cuisines": "biryani", "cost": 900.0,
                                                  "avg_rating": 4.0, "segment": "Featured top performers", "link": "https://example.com/og"}],
        "recommend": recommend,
        "sentiment": lambda self, text: {"sentiment": "positive", "probabilities": {"negative": 0.1, "neutral": 0.2, "positive": 0.7}, "estimated_rating": 4.2},
        "expected_rating": lambda self, payload: {"expected_rating": 3.7, "note": "Weak model."},
    }
    for name, function in methods.items():
        monkeypatch.setattr(ApiClient, name, function)
    return seen


def open_app() -> AppTest:
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def test_app_loads_and_shows_the_api_status(fake_api):
    at = open_app()
    assert not at.exception
    assert "API online" in at.sidebar.success[0].value


def test_recommendation_flow_sends_the_preferences_and_shows_a_card(fake_api):
    at = open_app()
    at.multiselect(key="rec_cuisines").select("biryani")
    at.slider(key="rec_budget").set_value((300, 900))
    at.slider(key="rec_min_rating").set_value(3.5)
    at.button(key="recommend").click().run()
    assert not at.exception
    assert any("1. Paradise" in m.value for m in at.markdown)
    sent = fake_api["preferences"]
    assert sent["cuisines"] == ["biryani"] and sent["budget_min"] == 300 and sent["budget_max"] == 900 and sent["min_rating"] == 3.5


def test_minimum_rating_zero_means_any(fake_api):
    at = open_app()
    at.button(key="recommend").click().run()
    assert fake_api["preferences"]["min_rating"] is None


def test_empty_result_shows_a_warning(fake_api, monkeypatch):
    monkeypatch.setattr(ApiClient, "recommend", lambda self, preferences: [])
    at = open_app()
    at.button(key="recommend").click().run()
    assert "No restaurant matches" in at.warning[0].value


def test_api_error_is_shown_not_raised(fake_api, monkeypatch):
    def failing(self, preferences):
        raise ApiError("Unknown cuisines: ['x']", 422)

    monkeypatch.setattr(ApiClient, "recommend", failing)
    at = open_app()
    at.button(key="recommend").click().run()
    assert not at.exception
    assert "Unknown cuisines" in at.error[0].value


def test_offline_api_stops_the_app_with_a_helpful_message(fake_api, monkeypatch):
    def offline(self):
        raise ApiError("Cannot reach the API at http://localhost:8000.")

    monkeypatch.setattr(ApiClient, "health", offline)
    at = open_app()
    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)
    assert not at.sidebar.radio


@pytest.mark.parametrize("page", ["Similar restaurants", "Explore the catalogue"])
def test_browse_pages_render(fake_api, page):
    at = open_app()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception


def test_review_analyzer_and_estimate_pages(fake_api):
    at = open_app()
    at.sidebar.radio(key="page").set_value("Review analyzer").run()
    at.button(key="analyze").click().run()
    assert [(m.label, m.value) for m in at.metric] == [("Sentiment", "Positive"), ("Estimated rating", "4.2 / 5")]
    at.sidebar.radio(key="page").set_value("New restaurant estimate").run()
    at.button(key="estimate").click().run()
    assert not at.exception and at.metric[0].value == "3.70 / 5"
