"""Request and response models of the API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator


class Restaurant(BaseModel):
    name: str
    cost: float = Field(description="Estimated cost per person (INR)")
    cuisines: str
    avg_rating: Optional[float] = Field(None, description="Average rating from reviews; null when there are no reviews")
    review_count: int = 0
    segment: str
    link: str
    serves_late: bool = False
    has_collection: bool = False


class RestaurantDetail(Restaurant):
    timings: str
    collections: str
    sentiment_score: Optional[float] = Field(None, description="Average review sentiment, -1 (negative) to 1 (positive)")
    pct_low_rating: Optional[float] = Field(None, description="Share of 1-2 star reviews")


class RestaurantList(BaseModel):
    total: int
    items: list[Restaurant]


class RecommendationRequest(BaseModel):
    cuisines: list[str] = Field(default_factory=list, description="Wanted cuisines, for example ['biryani', 'north indian']")
    budget_max: Optional[float] = Field(None, gt=0, description="Maximum cost per person")
    budget_min: Optional[float] = Field(None, ge=0, description="Minimum cost per person")
    min_rating: Optional[float] = Field(None, ge=1, le=5, description="Minimum average rating")
    serves_late: bool = False
    in_collection: bool = False
    include_unrated: bool = Field(False, description="Keep restaurants without reviews when min_rating is set")
    budget_tolerance: float = Field(0.0, ge=0, le=1, description="Share above budget_max that is still allowed, with a lower score")
    top_n: int = Field(10, ge=1, le=50)

    @model_validator(mode="after")
    def check_budget_range(self) -> "RecommendationRequest":
        if self.budget_min is not None and self.budget_max is not None and self.budget_min > self.budget_max:
            raise ValueError("budget_min must not be larger than budget_max")
        return self


class Recommendation(BaseModel):
    name: str
    score: float
    matched_cuisines: str
    cost: float
    avg_rating: Optional[float] = None
    segment: str
    note: str = ""
    link: str


class SimilarRestaurant(BaseModel):
    name: str
    similarity: float
    shared_cuisines: str
    cost: float
    avg_rating: Optional[float] = None
    segment: str
    link: str


class SentimentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000, description="Review text")


class SentimentResponse(BaseModel):
    sentiment: str = Field(description="negative, neutral or positive")
    probabilities: dict[str, float]
    estimated_rating: float = Field(description="Star rating (1 to 5) estimated from the text")


class RestaurantRatingRequest(BaseModel):
    cost: float = Field(gt=0, description="Planned cost per person")
    cuisines: list[str] = Field(min_length=1, description="Cuisines served")
    collection_count: int = Field(0, ge=0, description="Number of Zomato collections the restaurant is in")
    serves_late: bool = False
    is_24_hours: bool = False


class RestaurantRatingResponse(BaseModel):
    expected_rating: float
    note: str


class Segment(BaseModel):
    name: str
    restaurants: int
    avg_cost: float
    avg_rating: float
    share_low_rating: float = Field(description="Average share of 1-2 star reviews")
    description: str


class Health(BaseModel):
    status: str
    restaurants: int
    models: dict[str, bool]
