"""Unit tests for the hypothesis testing helpers."""
import numpy as np
import pandas as pd

from src.evaluation.hypothesis import (
    correlation_report,
    decision,
    format_p,
    proportion_report,
    two_group_report,
)


def test_correlation_report_detects_perfect_relationship():
    x = pd.Series(np.arange(20, dtype=float))
    report = correlation_report(x, x * 2 + 1)
    assert report["n"] == 20
    assert round(report["pearson_r"], 6) == 1.0
    assert round(report["spearman_rho"], 6) == 1.0
    assert report["pearson_p"] < 0.001


def test_two_group_report_finds_clear_difference():
    rng = np.random.default_rng(0)
    high = pd.Series(rng.normal(4.5, 0.3, 80))
    low = pd.Series(rng.normal(3.0, 0.3, 80))
    report = two_group_report(high, low, alternative="greater")
    assert report["mean_diff"] > 1.0
    assert report["mann_whitney_p"] < 0.001
    assert report["welch_p"] < 0.001
    assert report["cles"] > 0.95


def test_two_group_report_identical_groups_have_cles_half():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    report = two_group_report(values, values)
    assert report["cles"] == 0.5
    assert report["mean_diff"] == 0.0


def test_decision_uses_alpha():
    assert decision(0.01) == "Reject H0"
    assert decision(0.2) == "Fail to reject H0"


def test_proportion_report_detects_different_shares():
    low = pd.Series([1.0] * 80 + [5.0] * 20)    # 80% low ratings
    high = pd.Series([1.0] * 20 + [5.0] * 80)   # 20% low ratings
    report = proportion_report(low, high, lambda s: s <= 2)
    assert report["share_a"] == 0.8
    assert report["share_b"] == 0.2
    assert report["p"] < 0.001


def test_format_p_switches_to_threshold_text():
    assert format_p(0.0000001) == "< 0.001"
    assert format_p(0.0432) == "0.043"
