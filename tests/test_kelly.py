import numpy as np
import pandas as pd

from bjsim.kelly import compute_bet_ramp, hours_to_confidence, risk_of_ruin, simulate_bankroll_paths


def _edge_table():
    return pd.DataFrame(
        {
            "tc_bucket": [-2, -1, 0, 1, 2, 3],
            "edge": [-0.02, -0.01, 0.0, 0.01, 0.02, 0.03],
            "variance": [1.3, 1.3, 1.3, 1.3, 1.3, 1.3],
            "n_hands": [1000] * 6,
        }
    )


def test_bet_ramp_floors_negative_edge_at_min_bet():
    ramp = compute_bet_ramp(_edge_table(), bankroll_units=500, kelly_multiplier=1.0, min_bet=1, max_bet=12)
    assert ramp.loc[-2] == 1.0
    assert ramp.loc[-1] == 1.0
    assert ramp.loc[0] == 1.0


def test_bet_ramp_increases_with_edge_and_caps_at_max_bet():
    ramp = compute_bet_ramp(_edge_table(), bankroll_units=500, kelly_multiplier=1.0, min_bet=1, max_bet=12)
    assert ramp.loc[1] < ramp.loc[2] < ramp.loc[3]
    assert ramp.loc[3] <= 12.0


def test_risk_of_ruin_is_zero_for_a_pure_winning_walk():
    paths = np.tile(np.arange(1, 101, dtype=np.float32), (50, 1))  # monotonically increasing bankroll
    assert risk_of_ruin(paths, ruin_threshold=0.0) == 0.0


def test_risk_of_ruin_is_one_when_every_path_hits_zero():
    paths = np.zeros((10, 5), dtype=np.float32)
    assert risk_of_ruin(paths, ruin_threshold=0.0) == 1.0


def test_hours_to_confidence_finds_early_crossing_for_strong_edge():
    rng = np.random.default_rng(0)
    # Strong, low-variance positive edge -> should cross 90% confidence quickly.
    steps = rng.normal(loc=0.05, scale=0.1, size=(2000, 500)).astype(np.float32)
    paths = 500 + np.cumsum(steps, axis=1)
    result = hours_to_confidence(paths, bankroll_units=500, hands_per_hour=80, confidence_levels=(0.90,))
    level = result["by_level"][0.90]
    assert level["hands"] is not None
    assert level["hours"] == level["hands"] / 80


def test_hours_to_confidence_returns_none_when_never_reached():
    paths = np.full((100, 50), 499.0, dtype=np.float32)  # always below starting bankroll
    result = hours_to_confidence(paths, bankroll_units=500, hands_per_hour=80, confidence_levels=(0.90,))
    level = result["by_level"][0.90]
    assert level["hands"] is None
    assert level["hours"] is None


def test_simulate_bankroll_paths_shape_and_start_offset():
    blocks = [np.array([1.0, -1.0, 2.0], dtype=np.float32), np.array([-2.0, 3.0], dtype=np.float32)]
    paths = simulate_bankroll_paths(blocks, n_trajectories=20, n_hands=10, bankroll_units=100, seed=1)
    assert paths.shape == (20, 10)
    assert np.all(paths[:, 0] != 100)  # first hand's result has already been applied
