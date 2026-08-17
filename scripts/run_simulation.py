#!/usr/bin/env python
"""End-to-end pipeline: simulate hands, measure edge/variance by true count,
derive a Kelly bet ramp, and estimate risk of ruin via block-bootstrapped
bankroll paths. Writes CSVs, plots, and a headline summary to --outdir.

    python scripts/run_simulation.py --n-hands 3000000
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from bjsim.analysis import edge_by_true_count, fit_edge_line, overall_edge, smoothed_edge_table
from bjsim.engine import simulate
from bjsim.kelly import (
    apply_bet_ramp,
    build_shoe_blocks,
    compute_bet_ramp,
    hours_to_confidence,
    risk_of_ruin,
    simulate_bankroll_paths,
)
from bjsim.plotting import (
    plot_bankroll_fan,
    plot_bet_ramp,
    plot_confidence_curve,
    plot_edge_vs_true_count,
    plot_ror_vs_bankroll,
)
from bjsim.rules import Rules


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-hands", type=int, default=3_000_000, help="hands for the flat-bet edge simulation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bankroll", type=float, default=500.0, help="starting bankroll, in betting units")
    p.add_argument("--kelly-multiplier", type=float, default=0.5, help="1.0 = full Kelly, 0.5 = half Kelly")
    p.add_argument("--min-bet", type=float, default=1.0)
    p.add_argument("--max-bet", type=float, default=12.0)
    p.add_argument("--hands-per-hour", type=float, default=80.0)
    p.add_argument("--n-trajectories", type=int, default=10_000)
    p.add_argument("--horizon-hands", type=int, default=20_000, help="bankroll-path length per trajectory")
    p.add_argument(
        "--confidence-levels", type=float, nargs="+", default=[0.50, 0.55, 0.60, 0.70, 0.80, 0.90],
    )
    p.add_argument("--highlight-tc", type=int, default=4, help="true count to headline in the summary")
    p.add_argument("--outdir", type=str, default="results")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rules = Rules()
    clip = (-6, 10)

    t0 = time.time()
    print(f"Simulating {args.n_hands:,} hands (flat bet, seed={args.seed})...")
    df = simulate(rules, args.n_hands, seed=args.seed)
    sim_time = time.time() - t0
    print(f"  done in {sim_time:.1f}s ({args.n_hands / sim_time:,.0f} hands/sec)")

    df.to_parquet(os.path.join(args.outdir, "hand_results.parquet"))

    edge_table = edge_by_true_count(df, clip=clip)
    edge_table.to_csv(os.path.join(args.outdir, "edge_by_true_count.csv"), index=False)

    intercept, slope = fit_edge_line(df)
    smoothed = smoothed_edge_table(edge_table, intercept, slope)
    smoothed.to_csv(os.path.join(args.outdir, "edge_by_true_count_smoothed.csv"), index=False)
    plot_edge_vs_true_count(edge_table, os.path.join(args.outdir, "edge_vs_true_count.png"), fit=(intercept, slope))
    print(f"  edge(TC) ~= {intercept*100:+.3f}% + {slope*100:.3f}%/count (OLS)")

    house_edge_overall = overall_edge(df)

    # Bet ramp is derived from the smoothed edge table, not the raw noisy
    # buckets -- see analysis.fit_edge_line for why.
    half_kelly_ramp = compute_bet_ramp(
        smoothed, args.bankroll, kelly_multiplier=args.kelly_multiplier,
        min_bet=args.min_bet, max_bet=args.max_bet,
    )
    full_kelly_ramp = compute_bet_ramp(
        smoothed, args.bankroll, kelly_multiplier=1.0,
        min_bet=args.min_bet, max_bet=args.max_bet,
    )
    half_kelly_ramp.to_csv(os.path.join(args.outdir, "bet_ramp_half_kelly.csv"))
    plot_bet_ramp(half_kelly_ramp, os.path.join(args.outdir, "bet_ramp.png"), label=f"{args.kelly_multiplier:g}x Kelly")

    print(f"Building block-bootstrap bankroll paths ({args.n_trajectories:,} x {args.horizon_hands:,} hands)...")
    t1 = time.time()
    df_scaled = apply_bet_ramp(df, half_kelly_ramp, clip)
    shoe_blocks = build_shoe_blocks(df_scaled)
    paths = simulate_bankroll_paths(
        shoe_blocks, args.n_trajectories, args.horizon_hands, args.bankroll, seed=args.seed
    )
    print(f"  done in {time.time() - t1:.1f}s")

    ror = risk_of_ruin(paths, ruin_threshold=0.0)
    conf = hours_to_confidence(paths, args.bankroll, args.hands_per_hour, confidence_levels=tuple(args.confidence_levels))

    plot_bankroll_fan(paths, args.bankroll, os.path.join(args.outdir, "bankroll_paths.png"))
    plot_confidence_curve(
        conf["frac_positive_curve"], args.hands_per_hour, os.path.join(args.outdir, "confidence_curve.png")
    )

    print("Sweeping bankroll size to quantify the ruin/bankroll tradeoff...")
    bankroll_multiples = (0.25, 0.5, 1.0, 2.0, 4.0)
    sweep_bankrolls = [args.bankroll * m for m in bankroll_multiples]
    sweep_trajectories = max(2_000, args.n_trajectories // 4)
    sweep_ror = []
    for b in sweep_bankrolls:
        ramp_b = compute_bet_ramp(
            smoothed, b, kelly_multiplier=args.kelly_multiplier, min_bet=args.min_bet, max_bet=args.max_bet
        )
        scaled_b = apply_bet_ramp(df, ramp_b, clip)
        blocks_b = build_shoe_blocks(scaled_b)
        paths_b = simulate_bankroll_paths(blocks_b, sweep_trajectories, args.horizon_hands, b, seed=args.seed + 1)
        sweep_ror.append(risk_of_ruin(paths_b, ruin_threshold=0.0) * 100)
    plot_ror_vs_bankroll(sweep_bankrolls, sweep_ror, os.path.join(args.outdir, "ror_vs_bankroll.png"))
    pd.DataFrame({"bankroll_units": sweep_bankrolls, "risk_of_ruin_pct": sweep_ror}).to_csv(
        os.path.join(args.outdir, "ror_vs_bankroll.csv"), index=False
    )

    highlight_edge = (intercept + slope * args.highlight_tc) * 100

    rules_desc = (
        f"{rules.num_decks}-deck, "
        f"{'H17' if rules.dealer_hits_soft_17 else 'S17'}, "
        f"{'DAS' if rules.double_after_split else 'no DAS'}, "
        f"{int(rules.penetration * 100)}% penetration"
    )

    summary = {
        "n_hands_simulated": args.n_hands,
        "hands_per_sec": round(args.n_hands / sim_time, 1),
        "rules": rules_desc,
        "overall_house_edge_pct": round(house_edge_overall * 100, 3),
        "highlight_true_count": args.highlight_tc,
        "highlight_edge_pct": round(highlight_edge, 3),
        "bankroll_units": args.bankroll,
        "kelly_multiplier": args.kelly_multiplier,
        "bet_spread": f"{args.min_bet:g}-{args.max_bet:g} units",
        "n_trajectories": args.n_trajectories,
        "horizon_hands": args.horizon_hands,
        "risk_of_ruin_pct": round(ror * 100, 2),
        "confidence_by_level": {
            f"{level*100:g}%": {
                "hands": v["hands"],
                "hours": round(v["hours"], 1) if v["hours"] else None,
            }
            for level, v in conf["by_level"].items()
        },
        "hands_per_hour_assumed": args.hands_per_hour,
        "ror_vs_bankroll": {str(b): round(r, 2) for b, r in zip(sweep_bankrolls, sweep_ror)},
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Headline results ---")
    print(f"Overall house edge under flat betting: {summary['overall_house_edge_pct']}%")
    print(f"Player edge at true count +{args.highlight_tc}: {summary['highlight_edge_pct']}% under {rules_desc}")
    print(
        f"With a {args.bankroll:g}-unit bankroll, {args.kelly_multiplier:g}x-Kelly ramp "
        f"({args.min_bet:g}-{args.max_bet:g} units), risk of ruin = {summary['risk_of_ruin_pct']}%."
    )
    for level_str, v in summary["confidence_by_level"].items():
        if v["hours"] is not None:
            print(f"  ~{v['hours']} hours to reach {level_str} confidence of a positive outcome.")
        else:
            print(f"  {level_str} confidence not reached within the {args.horizon_hands:,}-hand horizon.")
    print(f"\nWrote CSVs, plots, and summary.json to {args.outdir}/")


if __name__ == "__main__":
    main()
