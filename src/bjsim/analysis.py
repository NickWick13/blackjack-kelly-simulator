"""Vectorized aggregation of flat-bet simulation results into edge/variance
as a function of true count.

Because the simulation bets a flat 1 unit per hand, `result_units` is
already the per-unit P&L, so its mean within a true-count bucket *is* the
empirical edge at that count, and its variance is the per-hand variance
used later for Kelly sizing.
"""

import numpy as np
import pandas as pd


def bucket_true_count(true_count: np.ndarray, clip: tuple[int, int] = (-6, 10)) -> np.ndarray:
    return np.clip(np.round(true_count), clip[0], clip[1]).astype(int)


def edge_by_true_count(df: pd.DataFrame, clip: tuple[int, int] = (-6, 10)) -> pd.DataFrame:
    """Returns one row per integer true-count bucket: edge, variance,
    standard error, and sample size.
    """
    bucketed = df.assign(tc_bucket=bucket_true_count(df["true_count"].to_numpy(), clip))
    grouped = bucketed.groupby("tc_bucket")["result_units"].agg(edge="mean", variance="var", n_hands="count")
    grouped["stderr"] = np.sqrt(grouped["variance"] / grouped["n_hands"])
    return grouped.reset_index().sort_values("tc_bucket").reset_index(drop=True)


def overall_edge(df: pd.DataFrame) -> float:
    return float(df["result_units"].mean())


def fit_edge_line(df: pd.DataFrame) -> tuple[float, float]:
    """OLS fit of result_units ~ true_count on the raw per-hand data.

    Regressing on the unbucketed count (rather than the bucket means) is the
    standard approach in the advantage-play literature (e.g. Schlesinger's
    "Blackjack Attack" effect-of-count regressions): it weights each true
    count by how often it's actually encountered, and gives a stable,
    monotonic edge(TC) estimate even where a raw bucket has few samples --
    which matters most exactly where it's most tempting to bet big, at the
    high, rarely-seen counts. Returns (intercept, slope).
    """
    slope, intercept = np.polyfit(df["true_count"].to_numpy(), df["result_units"].to_numpy(), 1)
    return float(intercept), float(slope)


def smoothed_edge_table(edge_table: pd.DataFrame, intercept: float, slope: float) -> pd.DataFrame:
    """Replace the noisy per-bucket edge with the regression line, and pool
    variance into a single figure (variance is roughly flat across counts in
    practice, and the low-count buckets have too few hands to estimate it
    reliably on their own).
    """
    out = edge_table.copy()
    out["edge"] = intercept + slope * out["tc_bucket"]
    pooled_variance = float(np.average(edge_table["variance"], weights=edge_table["n_hands"]))
    out["variance"] = pooled_variance
    return out
