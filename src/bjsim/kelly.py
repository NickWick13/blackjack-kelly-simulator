"""Kelly bet sizing and block-bootstrap risk-of-ruin analysis.

Bet ramp
--------
Blackjack outcomes aren't a simple binary win/lose, so we use the standard
approximation from the advantage-play literature (Thorp; Schlesinger,
"Blackjack Attack"): for a bet with small per-hand edge `e` and outcome
variance `v` (both per unit wagered), the Kelly-optimal fraction of
bankroll to wager is

    f* = e / v

applied per true-count bucket using the edge/variance table measured by
analysis.edge_by_true_count. A bankroll (in bet units) converts f* into an
actual bet size, which is then clipped to the table's [min_bet, max_bet]
spread. `kelly_multiplier` < 1 gives fractional Kelly (e.g. 0.5 = half
Kelly), which is standard practice for reducing variance against a noisy,
non-stationary edge estimate.

Risk of ruin
------------
Bankroll trajectories are built via a *block* bootstrap: whole shoes
(sequences of hands, in their original order) are resampled with
replacement and concatenated. This preserves the within-shoe
autocorrelation of the true count (and hence of bet size and edge) that an
i.i.d. hand-level bootstrap would destroy -- the same logic behind block
bootstrap methods for autocorrelated financial return series. Once the
(trajectories x hands) P&L matrix is built, all path statistics (ruin
probability, time-to-confidence) are fully vectorized.
"""

import numpy as np
import pandas as pd

from .analysis import bucket_true_count


def compute_bet_ramp(
    edge_table: pd.DataFrame,
    bankroll_units: float,
    kelly_multiplier: float = 0.5,
    min_bet: float = 1.0,
    max_bet: float = 12.0,
) -> pd.Series:
    f_star = np.clip(edge_table["edge"] / edge_table["variance"], 0.0, None)
    bet = np.clip(f_star * kelly_multiplier * bankroll_units, min_bet, max_bet)
    return pd.Series(bet.to_numpy(), index=edge_table["tc_bucket"].to_numpy(), name="bet_size")


def apply_bet_ramp(df: pd.DataFrame, bet_ramp: pd.Series, clip: tuple[int, int]) -> pd.DataFrame:
    """Rescale the flat 1-unit results by the ramp's bet size for each hand's
    true-count bucket. Valid because bet size scales blackjack P&L linearly
    without changing cards dealt or basic-strategy decisions.
    """
    out = df.copy()
    bucket = bucket_true_count(out["true_count"].to_numpy(), clip)
    out["tc_bucket"] = bucket
    out["bet_size"] = bet_ramp.reindex(bucket).to_numpy()
    out["scaled_result"] = out["result_units"] * out["bet_size"]
    return out


def build_shoe_blocks(df_scaled: pd.DataFrame) -> list[np.ndarray]:
    return [g["scaled_result"].to_numpy(dtype=np.float32) for _, g in df_scaled.groupby("shoe_id")]


def simulate_bankroll_paths(
    shoe_blocks: list[np.ndarray],
    n_trajectories: int,
    n_hands: int,
    bankroll_units: float,
    seed: int = 0,
) -> np.ndarray:
    """Block-bootstrap `n_trajectories` bankroll paths of length `n_hands`
    by resampling whole shoes with replacement. Returns an
    (n_trajectories, n_hands) array of bankroll level after each hand.
    """
    rng = np.random.default_rng(seed)
    n_blocks = len(shoe_blocks)
    paths = np.empty((n_trajectories, n_hands), dtype=np.float32)

    for t in range(n_trajectories):
        collected = []
        total = 0
        while total < n_hands:
            block = shoe_blocks[rng.integers(n_blocks)]
            collected.append(block)
            total += len(block)
        seq = np.concatenate(collected)[:n_hands]
        paths[t] = bankroll_units + np.cumsum(seq)

    return paths


def risk_of_ruin(paths: np.ndarray, ruin_threshold: float = 0.0) -> float:
    return float((paths <= ruin_threshold).any(axis=1).mean())


def hours_to_confidence(
    paths: np.ndarray,
    bankroll_units: float,
    hands_per_hour: float,
    confidence_levels: tuple[float, ...] = (0.60, 0.70, 0.75, 0.80, 0.90),
) -> dict:
    """For each confidence level, the first point at which the fraction of
    trajectories sitting above their starting bankroll reaches it -- in
    hands and hours. A level that's never reached within the simulated
    horizon maps to (None, None), which is itself informative: it means
    variance dominates the edge over that horizon.
    """
    frac_positive = (paths > bankroll_units).mean(axis=0)
    by_level = {}
    for level in confidence_levels:
        hit = np.flatnonzero(frac_positive >= level)
        if hit.size == 0:
            by_level[level] = {"hands": None, "hours": None}
        else:
            hands_needed = int(hit[0]) + 1
            by_level[level] = {"hands": hands_needed, "hours": hands_needed / hands_per_hour}
    return {"by_level": by_level, "frac_positive_curve": frac_positive}
