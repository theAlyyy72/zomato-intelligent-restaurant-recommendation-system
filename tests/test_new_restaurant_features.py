"""Tests for the feature row of a restaurant that is not in the data."""
import numpy as np

from src.features.build_features import build_attribute_row

COLUMNS = ["cost", "log_cost", "cost_bucket_code", "cuisine_count", "collection_count", "has_collection",
           "is_24_hours", "serves_late", "cuisine_biryani", "cuisine_north_indian", "cuisine_fast_food"]
FLAG_COLUMNS = [c for c in COLUMNS if c.startswith("cuisine_") and c != "cuisine_count"]


def test_attribute_row_has_the_training_columns_in_order():
    row = build_attribute_row(COLUMNS, 700, ["biryani", "north indian"], collection_count=2, serves_late=True)
    assert list(row.columns) == COLUMNS
    assert row.loc[0, "cuisine_biryani"] == 1 and row.loc[0, "cuisine_north_indian"] == 1 and row.loc[0, "cuisine_fast_food"] == 0
    assert row.loc[0, "cuisine_count"] == 2 and row.loc[0, "has_collection"] == 1 and row.loc[0, "serves_late"] == 1
    assert np.isclose(row.loc[0, "log_cost"], np.log1p(700))


def test_cost_bucket_matches_the_training_buckets():
    codes = [build_attribute_row(COLUMNS, cost, ["biryani"]).loc[0, "cost_bucket_code"] for cost in (500, 501, 1000, 1500, 1501)]
    assert codes == [0, 1, 1, 2, 3]


def test_rare_cuisine_counts_but_has_no_flag():
    row = build_attribute_row(COLUMNS, 400, ["biryani", "sushi"])
    assert row.loc[0, "cuisine_count"] == 2
    assert row[FLAG_COLUMNS].sum(axis=1)[0] == 1
