"""Streamlit web application.

Run from the project root (the API must be running):
    streamlit run app/frontend/streamlit_app.py
The API address is read from the API_URL environment variable (default http://localhost:8000).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make "app" importable when Streamlit starts this file directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.frontend.api_client import ApiClient, ApiError  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000")
PAGES = ["Find restaurants for me", "Similar restaurants", "Explore the catalogue", "Review analyzer", "New restaurant estimate"]

st.set_page_config(page_title="Zomato Restaurant Finder", page_icon=":fork_and_knife:", layout="wide")


@st.cache_resource
def get_client(base_url: str) -> ApiClient:
    return ApiClient(base_url)


client = get_client(API_URL)


@st.cache_data(ttl=600, show_spinner=False)
def load_cuisines(base_url: str) -> list[str]:
    return get_client(base_url).cuisines()


@st.cache_data(ttl=600, show_spinner=False)
def load_segments(base_url: str) -> list[dict]:
    return get_client(base_url).segments()


@st.cache_data(ttl=600, show_spinner=False)
def load_restaurant_names(base_url: str) -> list[str]:
    items = get_client(base_url).restaurants(limit=200, sort_by="name")["items"]
    return [item["name"] for item in items]


def cuisine_label(cuisine: str) -> str:
    return cuisine.title()


def show_rating(value) -> str:
    return "no reviews" if value is None or pd.isna(value) else f"{value:.2f}"


def restaurant_table(rows: list[dict], columns: list[str]) -> None:
    """Show restaurants as a table with a clickable Zomato link."""
    frame = pd.DataFrame(rows)[columns]
    config = {"link": st.column_config.LinkColumn("Zomato", display_text="Open")} if "link" in columns else {}
    st.dataframe(frame, hide_index=True, width="stretch", column_config=config)


# ------------------------------------------------------------------------------ pages
def page_recommend() -> None:
    st.header("Find restaurants for me")
    st.write("Tell us what you like. Restaurants are ranked by cuisine match, rating and price fit.")

    cuisines = load_cuisines(API_URL)
    left, right = st.columns(2)
    chosen = left.multiselect("Cuisines", cuisines, format_func=cuisine_label, key="rec_cuisines")
    budget = left.slider("Budget per person (INR)", 100, 3000, (200, 1000), step=50, key="rec_budget")
    min_rating = right.slider("Minimum rating (0 = any)", 0.0, 5.0, 0.0, 0.1, key="rec_min_rating")
    top_n = right.slider("Number of results", 3, 20, 8, key="rec_top_n")
    late = left.checkbox("Open late at night", key="rec_late")
    featured = left.checkbox("Only restaurants in a Zomato collection", key="rec_collection")
    unrated = right.checkbox("Include restaurants without reviews", value=True, key="rec_unrated")

    if st.button("Recommend", type="primary", key="recommend"):
        preferences = {
            "cuisines": chosen, "budget_min": float(budget[0]), "budget_max": float(budget[1]),
            "min_rating": min_rating if min_rating >= 1 else None, "serves_late": late, "in_collection": featured,
            "include_unrated": unrated, "top_n": top_n,
        }
        try:
            st.session_state["recommendations"] = client.recommend(preferences)
        except ApiError as error:
            st.session_state["recommendations"] = None
            st.error(error.message)

    results = st.session_state.get("recommendations")
    if results is None:
        return
    if not results:
        st.warning("No restaurant matches these preferences. Try a wider budget or a lower minimum rating.")
        return
    st.subheader(f"{len(results)} restaurants for you")
    for rank, item in enumerate(results, start=1):
        with st.container(border=True):
            text, cost, rating = st.columns([4, 1, 1])
            text.markdown(f"**{rank}. {item['name']}**")
            detail = f"{item['segment']}  |  matches: {item['matched_cuisines']}"
            text.caption(detail + (f"  |  {item['note']}" if item["note"] else ""))
            text.link_button("Open on Zomato", item["link"])
            cost.metric("Cost per person", f"{item['cost']:.0f}")
            rating.metric("Rating", show_rating(item["avg_rating"]))


def page_similar() -> None:
    st.header("Similar restaurants")
    st.write("Pick a restaurant you like and see which ones are most similar in cuisine, price, quality and segment.")
    names = load_restaurant_names(API_URL)
    default = names.index("Paradise") if "Paradise" in names else 0
    name = st.selectbox("Restaurant", names, index=default, key="similar_name")
    top_n = st.slider("Number of results", 3, 20, 8, key="similar_top_n")
    try:
        results = client.similar(name, top_n)
    except ApiError as error:
        st.error(error.message)
        return
    base = client.restaurant(name)
    st.caption(f"{base['name']}: {base['cuisines']} | cost {base['cost']:.0f} | rating {show_rating(base['avg_rating'])} | {base['segment']}")
    frame = pd.DataFrame(results)
    st.bar_chart(frame.set_index("name")["similarity"], horizontal=True)
    restaurant_table(results, ["name", "similarity", "shared_cuisines", "cost", "avg_rating", "segment", "link"])


def page_explore() -> None:
    st.header("Explore the catalogue")
    segments = load_segments(API_URL)
    columns = st.columns(len(segments))
    for column, segment in zip(columns, segments):
        with column.container(border=True):
            st.markdown(f"**{segment['name']}**")
            st.caption(segment["description"])
            st.metric("Restaurants", segment["restaurants"])
            st.write(f"Average cost {segment['avg_cost']:.0f} | rating {segment['avg_rating']:.2f} | 1-2 star reviews {segment['share_low_rating']:.0%}")

    st.subheader("Filter restaurants")
    first, second, third, fourth = st.columns(4)
    search = first.text_input("Name contains", key="explore_search")
    segment = second.selectbox("Segment", ["All"] + [s["name"] for s in segments], key="explore_segment")
    cuisine = third.selectbox("Cuisine", ["All"] + load_cuisines(API_URL), format_func=lambda c: c if c == "All" else cuisine_label(c), key="explore_cuisine")
    max_cost = fourth.slider("Maximum cost", 100, 3000, 3000, step=50, key="explore_max_cost")
    try:
        data = client.restaurants(search=search, segment=None if segment == "All" else segment,
                                  cuisine=None if cuisine == "All" else cuisine, max_cost=max_cost, limit=200)
    except ApiError as error:
        st.error(error.message)
        return
    st.write(f"{data['total']} restaurants")
    if not data["items"]:
        return
    restaurant_table(data["items"], ["name", "cost", "avg_rating", "review_count", "cuisines", "segment", "link"])
    rated = pd.DataFrame(data["items"]).dropna(subset=["avg_rating"])
    if not rated.empty:
        st.subheader("Cost versus rating")
        st.scatter_chart(rated, x="cost", y="avg_rating", color="segment")


def page_reviews() -> None:
    st.header("Review analyzer")
    st.write("Paste a review. The sentiment model reads the text and estimates the sentiment and the star rating.")
    text = st.text_area("Review text", "The biryani was amazing and the staff were very friendly, but we waited a long time for a table.",
                        height=140, key="review_text")
    if st.button("Analyze review", type="primary", key="analyze"):
        try:
            result = client.sentiment(text)
        except ApiError as error:
            st.error(error.message)
            return
        first, second = st.columns(2)
        first.metric("Sentiment", result["sentiment"].title())
        second.metric("Estimated rating", f"{result['estimated_rating']:.1f} / 5")
        st.bar_chart(pd.Series(result["probabilities"], name="probability"))
        st.caption("The neutral class is the hardest to recognise: three-star reviews mix praise and complaints.")


def page_new_restaurant() -> None:
    st.header("New restaurant estimate")
    st.write("What rating can be expected for a restaurant that has no reviews yet?")
    cuisines = load_cuisines(API_URL)
    left, right = st.columns(2)
    cost = left.number_input("Cost per person (INR)", 100, 5000, 800, step=50, key="new_cost")
    chosen = left.multiselect("Cuisines", cuisines, default=["north indian"] if "north indian" in cuisines else None,
                              format_func=cuisine_label, key="new_cuisines")
    collections = right.number_input("Number of Zomato collections", 0, 10, 0, key="new_collections")
    late = right.checkbox("Open late at night", key="new_late")
    all_day = right.checkbox("Open 24 hours", key="new_24h")
    if st.button("Estimate rating", type="primary", key="estimate"):
        if not chosen:
            st.warning("Choose at least one cuisine.")
            return
        try:
            result = client.expected_rating({"cost": cost, "cuisines": chosen, "collection_count": collections,
                                             "serves_late": late, "is_24_hours": all_day})
        except ApiError as error:
            st.error(error.message)
            return
        st.metric("Expected rating", f"{result['expected_rating']:.2f} / 5")
        st.info(result["note"])


# ---------------------------------------------------------------------------- layout
st.sidebar.title("Zomato Restaurant Finder")
try:
    status = client.health()
    st.sidebar.success(f"API online: {status['restaurants']} restaurants")
except ApiError as error:
    st.sidebar.error("API offline")
    st.error(error.message)
    st.stop()

page = st.sidebar.radio("Go to", PAGES, key="page")
{
    PAGES[0]: page_recommend,
    PAGES[1]: page_similar,
    PAGES[2]: page_explore,
    PAGES[3]: page_reviews,
    PAGES[4]: page_new_restaurant,
}[page]()
