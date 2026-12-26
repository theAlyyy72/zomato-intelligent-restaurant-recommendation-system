"""FastAPI application.

Run from the project root:
    uvicorn app.backend.main:app --reload
Interactive documentation: http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request

from app.backend.schemas import (
    Health,
    Recommendation,
    RecommendationRequest,
    Restaurant,
    RestaurantDetail,
    RestaurantList,
    RestaurantRatingRequest,
    RestaurantRatingResponse,
    Segment,
    SentimentRequest,
    SentimentResponse,
    SimilarRestaurant,
)
from app.backend.services import AppService

DESCRIPTION = """
Restaurant intelligence for Zomato data: search restaurants, get personalised recommendations from preferences,
find similar restaurants, analyse review text and estimate the rating of a new restaurant.
"""


def get_service(request: Request) -> AppService:
    """The service is created once at start-up and stored on the application."""
    return request.app.state.service


def create_app(service_factory: Optional[Callable[[], AppService]] = None) -> FastAPI:
    """Build the application. A different service factory can be passed in (used by the tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = (service_factory or AppService)()
        yield

    app = FastAPI(title="Zomato Restaurant Intelligence API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan)

    @app.get("/health", response_model=Health, tags=["system"])
    def health(service: AppService = Depends(get_service)):
        return service.health()

    @app.get("/cuisines", response_model=list[str], tags=["catalogue"])
    def cuisines(service: AppService = Depends(get_service)):
        """All cuisines that can be used in preferences."""
        return service.cuisines()

    @app.get("/segments", response_model=list[Segment], tags=["catalogue"])
    def segments(service: AppService = Depends(get_service)):
        """The three customer-facing restaurant segments found by clustering."""
        return service.segments()

    @app.get("/restaurants", response_model=RestaurantList, tags=["catalogue"])
    def restaurants(
        search: Optional[str] = Query(None, description="Part of the restaurant name"),
        cuisine: Optional[str] = Query(None, description="One cuisine, for example 'biryani'"),
        min_rating: Optional[float] = Query(None, ge=1, le=5),
        max_cost: Optional[float] = Query(None, gt=0),
        segment: Optional[str] = Query(None),
        sort_by: str = Query("rating", pattern="^(rating|cost|name)$"),
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        service: AppService = Depends(get_service),
    ):
        total, items = service.list_restaurants(search, cuisine, min_rating, max_cost, segment, sort_by, limit, offset)
        return {"total": total, "items": items}

    @app.get("/restaurants/{name:path}/similar", response_model=list[SimilarRestaurant], tags=["recommendations"])
    def similar(name: str, top_n: int = Query(10, ge=1, le=50), service: AppService = Depends(get_service)):
        """Restaurants most similar in cuisine, price, quality and segment."""
        try:
            return service.similar(name, top_n)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=error.args[0])

    @app.get("/restaurants/{name:path}", response_model=RestaurantDetail, tags=["catalogue"])
    def restaurant(name: str, service: AppService = Depends(get_service)):
        try:
            return service.get_restaurant(name)
        except KeyError as error:
            raise HTTPException(status_code=404, detail=error.args[0])

    @app.post("/recommendations", response_model=list[Recommendation], tags=["recommendations"])
    def recommendations(request: RecommendationRequest, service: AppService = Depends(get_service)):
        """Restaurants that match the stated cuisines, budget and minimum rating."""
        try:
            return service.recommend(request.model_dump())
        except ValueError as error:  # unknown cuisine
            raise HTTPException(status_code=422, detail=str(error))

    @app.post("/sentiment", response_model=SentimentResponse, tags=["predictions"])
    def sentiment(request: SentimentRequest, service: AppService = Depends(get_service)):
        """Sentiment and estimated star rating of a review text."""
        return service.analyze_review(request.text)

    @app.post("/predict/restaurant-rating", response_model=RestaurantRatingResponse, tags=["predictions"])
    def restaurant_rating(request: RestaurantRatingRequest, service: AppService = Depends(get_service)):
        """Expected rating of a new restaurant from its price, cuisines and collections."""
        try:
            return service.expected_rating(**request.model_dump())
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))

    return app


app = create_app()
