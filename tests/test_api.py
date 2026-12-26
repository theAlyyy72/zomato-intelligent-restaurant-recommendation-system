"""Tests of the REST API (real data, models trained once per session)."""
import shutil
from urllib.parse import quote

import pytest

from app.backend.services import AppService
from src.models.train import MODEL_FILES


def test_health_reports_data_and_models(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["restaurants"] == 105
    assert all(body["models"].values())


def test_cuisines_and_segments(client):
    assert "biryani" in client.get("/cuisines").json()
    segments = client.get("/segments").json()
    assert [s["name"] for s in segments] == ["Budget quick bites", "Engaged mid-range spots", "Featured top performers"]
    assert sum(s["restaurants"] for s in segments) == 100


def test_restaurant_list_filters_and_sorting(client):
    body = client.get("/restaurants", params={"cuisine": "biryani", "max_cost": 700, "sort_by": "cost", "limit": 5}).json()
    assert body["total"] >= len(body["items"]) > 0
    costs = [item["cost"] for item in body["items"]]
    assert costs == sorted(costs) and max(costs) <= 700
    rated = client.get("/restaurants", params={"min_rating": 4.5}).json()["items"]
    assert rated and all(item["avg_rating"] >= 4.5 for item in rated)
    found = client.get("/restaurants", params={"search": "paradise"}).json()["items"]
    assert any(item["name"] == "Paradise" for item in found)


def test_restaurant_list_rejects_bad_parameters(client):
    assert client.get("/restaurants", params={"sort_by": "price"}).status_code == 422
    assert client.get("/restaurants", params={"limit": 0}).status_code == 422
    assert client.get("/restaurants", params={"min_rating": 9}).status_code == 422


def test_restaurant_without_reviews_has_null_rating(client):
    unrated = client.get("/restaurants", params={"search": "IndiBlaze"}).json()["items"][0]
    assert unrated["avg_rating"] is None and unrated["review_count"] == 0


@pytest.mark.parametrize("name", ["Paradise", "paradise", "AB's - Absolute Barbecues", "3B's - Buddies, Bar & Barbecue"])
def test_restaurant_detail_handles_case_and_special_characters(client, name):
    response = client.get(f"/restaurants/{quote(name, safe='')}")
    assert response.status_code == 200
    assert response.json()["name"].lower() == name.lower()


def test_unknown_restaurant_gives_404_with_hint(client):
    response = client.get("/restaurants/Paradis")
    assert response.status_code == 404
    assert "Did you mean" in response.json()["detail"]


def test_similar_restaurants(client):
    items = client.get("/restaurants/Paradise/similar", params={"top_n": 5}).json()
    assert len(items) == 5
    assert "Paradise" not in [item["name"] for item in items]
    similarities = [item["similarity"] for item in items]
    assert similarities == sorted(similarities, reverse=True)
    assert client.get("/restaurants/Nope/similar").status_code == 404


def test_recommendations_respect_the_constraints(client):
    wishes = {"cuisines": ["italian", "continental"], "budget_min": 1000, "budget_max": 2000, "min_rating": 4.0, "top_n": 5}
    items = client.post("/recommendations", json=wishes).json()
    assert 0 < len(items) <= 5
    assert all(1000 <= item["cost"] <= 2000 and item["avg_rating"] >= 4.0 for item in items)
    assert items[0]["matched_cuisines"] != "none"


def test_recommendations_validate_input(client):
    unknown = client.post("/recommendations", json={"cuisines": ["biryanni"]})
    assert unknown.status_code == 422 and "Unknown cuisines" in unknown.json()["detail"]
    assert client.post("/recommendations", json={"budget_min": 900, "budget_max": 100}).status_code == 422
    assert client.post("/recommendations", json={"top_n": 0}).status_code == 422
    assert client.post("/recommendations", json={"min_rating": 0.5}).status_code == 422


def test_recommendations_without_filters_return_the_best_rated(client):
    items = client.post("/recommendations", json={"top_n": 3}).json()
    assert len(items) == 3 and all(item["avg_rating"] is None or item["avg_rating"] > 3.5 for item in items)


def test_sentiment_separates_praise_and_complaints(client):
    good = client.post("/sentiment", json={"text": "Amazing food, loved the service!"}).json()
    bad = client.post("/sentiment", json={"text": "Worst experience ever, rude staff and cold food"}).json()
    assert good["sentiment"] == "positive" and bad["sentiment"] == "negative"
    assert good["estimated_rating"] > 4 > 2 > bad["estimated_rating"]
    assert abs(sum(good["probabilities"].values()) - 1) < 0.01


def test_sentiment_validates_text(client):
    assert client.post("/sentiment", json={"text": ""}).status_code == 422
    assert client.post("/sentiment", json={"text": "x" * 5001}).status_code == 422


def test_expected_rating_for_a_new_restaurant(client):
    ok = client.post("/predict/restaurant-rating", json={"cost": 1200, "cuisines": ["italian"], "collection_count": 2}).json()
    assert 1 <= ok["expected_rating"] <= 5
    assert client.post("/predict/restaurant-rating", json={"cost": 1200, "cuisines": ["klingon"]}).status_code == 422
    assert client.post("/predict/restaurant-rating", json={"cost": 0, "cuisines": ["italian"]}).status_code == 422
    assert client.post("/predict/restaurant-rating", json={"cost": 500, "cuisines": []}).status_code == 422


def test_saved_models_are_reused_instead_of_retrained(models_dir):
    before = {name: (models_dir / file).stat().st_mtime_ns for name, file in MODEL_FILES.items()}
    AppService(models_dir=models_dir)
    after = {name: (models_dir / file).stat().st_mtime_ns for name, file in MODEL_FILES.items()}
    assert before == after


def test_a_broken_model_file_triggers_retraining(tmp_path, models_dir):
    for file in MODEL_FILES.values():
        shutil.copy(models_dir / file, tmp_path / file)
    (tmp_path / MODEL_FILES["sentiment"]).write_bytes(b"not a model")
    service = AppService(models_dir=tmp_path)
    assert service.analyze_review("great food")["sentiment"] == "positive"
