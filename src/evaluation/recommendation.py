"""Offline evaluation of the recommender.

There are no clicks or orders in the data, so quality is measured with proxies that
check whether recommendations are relevant in content: shared cuisines, similar price
and similar quality, plus how much of the catalogue the system uses.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.recommendation.content_based import split_cuisines


def jaccard(first: set, second: set) -> float:
    """Overlap of two sets: shared items divided by all items."""
    if not first and not second:
        return 0.0
    return len(first & second) / len(first | second)


def evaluate_item_lists(
    items: pd.DataFrame, recommend_fn: Callable[[str], list[str]], queries: list[str]
) -> pd.Series:
    """Average quality of the lists returned for many query restaurants.

    recommend_fn takes a restaurant name and returns a list of restaurant names.
    """
    table = items.set_index("name")
    cuisine_sets = {name: set(split_cuisines(text)) for name, text in table["cuisines"].items()}

    jaccards, bucket_gaps, rating_gaps, recommended = [], [], [], set()
    for query in queries:
        names = recommend_fn(query)
        recommended.update(names)
        for name in names:
            jaccards.append(jaccard(cuisine_sets[query], cuisine_sets[name]))
            bucket_gaps.append(abs(table.loc[query, "cost_bucket_code"] - table.loc[name, "cost_bucket_code"]))
            if table.loc[query, "has_reviews"] and table.loc[name, "has_reviews"]:
                rating_gaps.append(abs(table.loc[query, "avg_rating"] - table.loc[name, "avg_rating"]))

    bucket_gaps = np.array(bucket_gaps)
    return pd.Series(
        {
            "cuisine_overlap": float(np.mean(jaccards)),
            "same_or_adjacent_price_bucket": float((bucket_gaps <= 1).mean()),
            "avg_rating_gap": float(np.mean(rating_gaps)),
            "catalogue_coverage": len(recommended) / len(table),
        }
    )
