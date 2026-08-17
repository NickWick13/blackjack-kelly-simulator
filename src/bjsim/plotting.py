"""Plots for the simulation report. Kept independent of any particular
matplotlib style so they render sanely headless (Agg backend)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_edge_vs_true_count(edge_table: pd.DataFrame, path: str, fit: tuple[float, float] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = edge_table["tc_bucket"]
    y = edge_table["edge"] * 100
    err = edge_table["stderr"] * 100
    ax.errorbar(x, y, yerr=err, fmt="o", capsize=3, color="#1f6f8b", label="empirical (per-bucket)")
    if fit is not None:
        intercept, slope = fit
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, (intercept + slope * xs) * 100, color="#c1440e", linewidth=2, label="OLS fit (used for Kelly)")
        ax.legend()
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("True count")
    ax.set_ylabel("Player edge (%)")
    ax.set_title("Player edge vs. true count (Hi-Lo)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bet_ramp(bet_ramp: pd.Series, path: str, label: str = "Bet ramp") -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.step(bet_ramp.index, bet_ramp.values, where="mid", color="#c1440e", label=label)
    ax.set_xlabel("True count")
    ax.set_ylabel("Bet size (units)")
    ax.set_title("Kelly-derived bet ramp")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bankroll_fan(paths: np.ndarray, bankroll_units: float, path: str, n_show: int = 200) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_hands = paths.shape[1]
    x = np.arange(n_hands)
    idx = np.random.default_rng(0).choice(paths.shape[0], size=min(n_show, paths.shape[0]), replace=False)
    for i in idx:
        ax.plot(x, paths[i], color="#1f6f8b", alpha=0.05, linewidth=0.8)
    ax.plot(x, np.median(paths, axis=0), color="#c1440e", linewidth=2, label="median")
    ax.axhline(bankroll_units, color="gray", linewidth=0.8, linestyle="--", label="starting bankroll")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Hand number")
    ax.set_ylabel("Bankroll (units)")
    ax.set_title("Bootstrapped bankroll trajectories")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ror_vs_bankroll(bankrolls: list[float], ror_pct: list[float], path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(bankrolls, ror_pct, "o-", color="#1f6f8b")
    ax.set_xlabel("Starting bankroll (units)")
    ax.set_ylabel("Risk of ruin (%)")
    ax.set_title("Risk of ruin vs. bankroll size (same bet ramp)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confidence_curve(frac_positive_curve: np.ndarray, hands_per_hour: float, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    hours = np.arange(1, len(frac_positive_curve) + 1) / hands_per_hour
    ax.plot(hours, frac_positive_curve * 100, color="#1f6f8b")
    ax.set_xlabel("Hours played")
    ax.set_ylabel("% of trajectories ahead of starting bankroll")
    ax.set_title("Confidence of a positive outcome over time")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
