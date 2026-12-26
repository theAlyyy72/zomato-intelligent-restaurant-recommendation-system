"""Small client for the REST API (used by the Streamlit app)."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import requests

DEFAULT_API_URL = "http://localhost:8000"


class ApiError(Exception):
    """The API could not be reached or answered with an error."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 20.0):
        self.base_url = (base_url or os.environ.get("API_URL", DEFAULT_API_URL)).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _request(self, method: str, path: str, **kwargs) -> Any:
        try:
            response = self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
        except requests.RequestException as error:
            raise ApiError(
                f"Cannot reach the API at {self.base_url}. Start it with: uvicorn app.backend.main:app"
            ) from error
        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if isinstance(detail, list):  # validation errors of the API
                detail = "; ".join(f"{'.'.join(str(p) for p in item.get('loc', [])[1:])}: {item.get('msg')}" for item in detail)
            raise ApiError(str(detail), response.status_code)
        return response.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def cuisines(self) -> list[str]:
        return self._request("GET", "/cuisines")

    def segments(self) -> list[dict]:
        return self._request("GET", "/segments")

    def restaurants(self, **params) -> dict:
        return self._request("GET", "/restaurants", params={k: v for k, v in params.items() if v not in (None, "")})

    def restaurant(self, name: str) -> dict:
        return self._request("GET", f"/restaurants/{quote(name, safe='')}")

    def similar(self, name: str, top_n: int = 10) -> list[dict]:
        return self._request("GET", f"/restaurants/{quote(name, safe='')}/similar", params={"top_n": top_n})

    def recommend(self, preferences: dict) -> list[dict]:
        return self._request("POST", "/recommendations", json=preferences)

    def sentiment(self, text: str) -> dict:
        return self._request("POST", "/sentiment", json={"text": text})

    def expected_rating(self, payload: dict) -> dict:
        return self._request("POST", "/predict/restaurant-rating", json=payload)
