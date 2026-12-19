"""Small, reusable helpers for the hypothesis tests used in the project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05


def correlation_report(x: pd.Series, y: pd.Series) -> dict:
    """Pearson and Spearman correlation with two-sided p-values."""
    data = pd.concat([x, y], axis=1).dropna()
    pearson = stats.pearsonr(data.iloc[:, 0], data.iloc[:, 1])
    spearman = stats.spearmanr(data.iloc[:, 0], data.iloc[:, 1])
    return {
        "n": len(data),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
    }


def two_group_report(
    group_a: pd.Series, group_b: pd.Series, alternative: str = "two-sided"
) -> dict:
    """Compare two independent groups.

    Uses the Mann-Whitney U test as the main test (ratings are ordinal and
    skewed) and Welch's t-test as a robustness check. cles is the probability
    that a random value from group A is larger than one from group B
    (ties count half); 0.5 means no difference.
    """
    a, b = group_a.dropna().to_numpy(), group_b.dropna().to_numpy()
    mw = stats.mannwhitneyu(a, b, alternative=alternative)
    welch = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
    return {
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(a.mean() - b.mean()),
        "mann_whitney_u": float(mw.statistic),
        "mann_whitney_p": float(mw.pvalue),
        "welch_t": float(welch.statistic),
        "welch_p": float(welch.pvalue),
        "cles": float(mw.statistic / (len(a) * len(b))),
    }


def decision(p_value: float, alpha: float = ALPHA) -> str:
    """Return the text decision for a p-value."""
    return "Reject H0" if p_value < alpha else "Fail to reject H0"


def proportion_report(group_a: pd.Series, group_b: pd.Series, predicate) -> dict:
    """Chi-square test on the share of values that satisfy a condition.

    predicate is a function that returns a boolean Series, for example
    ``lambda s: s <= 2`` for "low rating".
    """
    hits_a, hits_b = predicate(group_a.dropna()), predicate(group_b.dropna())
    table = np.array(
        [[hits_a.sum(), (~hits_a).sum()], [hits_b.sum(), (~hits_b).sum()]]
    )
    chi2 = stats.chi2_contingency(table)
    return {
        "share_a": float(hits_a.mean()),
        "share_b": float(hits_b.mean()),
        "chi2": float(chi2.statistic),
        "p": float(chi2.pvalue),
    }


def format_p(p_value: float) -> str:
    """Readable p-value text for tables and printouts."""
    return "< 0.001" if p_value < 0.001 else f"{p_value:.3f}"
