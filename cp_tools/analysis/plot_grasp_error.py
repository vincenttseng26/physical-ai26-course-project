#!/usr/bin/env python3
"""How far from the cup is the first grasp, and is it farther where the training data have no nearby demonstration?

One panel per rollout, from the CSV files that failure_modes.py writes with --dataset. Every mark is an episode:
x is the distance from the blue cup's start to the nearest blue-cup start in the training data, y the horizontal
distance between hand and blue cup when the policy first closes the gripper. The correlation of the two is printed.

It also prints, and writes to a .json file next to the figure, how many episodes succeed with the first grasp within
--near of the cup and beyond it, and compares every pair of rollouts that started from the same states episode by
episode: median of the differences with its bootstrap interval, and a sign test.

Usage:
  python -I plot_grasp_error.py failure_modes_it1.csv failure_modes_it2.csv --labels "iteration 1" "iteration 2" \
      --out grasp_error.png
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import FACTORS, mcnemar_exact  # noqa: E402
from summarize_rollout import COLOR_FAILURE, COLOR_SUCCESS  # noqa: E402

DRAWS = 10_000  # bootstrap samples


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"nearest_demo_start", "grasp_error_xy", "status"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: no column {', '.join(sorted(missing))}; run failure_modes.py with --dataset")
    never = df["grasp_error_xy"].isna()
    if never.any():
        print(f"{path}: {never.sum()} episode(s) in which the gripper never closed are not shown")
    return df[~never]


def by_distance(df: pd.DataFrame, near: float) -> dict:
    """Successes and episodes with the first grasp within `near` m of the cup, and beyond."""
    close, ok = df["grasp_error_xy"] <= near, df["status"] == "succeeded"
    return {"median_cm": float(100 * df["grasp_error_xy"].median()),
            "within": [int((ok & close).sum()), int(close.sum())], "beyond": [int((ok & ~close).sum()), int((~close).sum())]}


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict | None:
    """First-grasp distance of b minus a, episode by episode; None if the two did not start from the same states."""
    both = a.merge(b, on="episode", suffixes=("_a", "_b"), validate="one_to_one")
    if both.empty or any(not np.allclose(both[f"{f}_a"], both[f"{f}_b"], rtol=1e-6, atol=1e-4) for f in FACTORS):
        return None
    d = 100 * (both["grasp_error_xy_b"] - both["grasp_error_xy_a"]).to_numpy()
    draws = np.random.default_rng(0).integers(len(d), size=(DRAWS, len(d)))
    closer, farther = int((d < 0).sum()), int((d > 0).sum())
    return {"episodes": len(d), "median_difference_cm": float(np.median(d)),
            "ci95_cm": np.percentile(np.median(d[draws], axis=1), [2.5, 97.5]).tolist(),
            "closer": closer, "farther": farther, "sign_test_p": mcnemar_exact(closer, farther)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--near", type=float, default=0.0125, help="m, limit for the count of successes by distance")
    ap.add_argument("--out", type=Path, default=Path("grasp_error.png"))
    args = ap.parse_args(argv)
    if len(args.labels) != len(args.csv):
        ap.error("one label per csv file")

    fig, axes = plt.subplots(1, len(args.csv), figsize=(2.9 * len(args.csv), 2.9), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    runs = {label: load(path) for label, path in zip(args.labels, args.csv)}
    for ax, (label, df) in zip(axes[0], runs.items()):
        x, y, ok = 100 * df["nearest_demo_start"], 100 * df["grasp_error_xy"], df["status"] == "succeeded"
        print(f"{label}: {len(df)} episodes, correlation {x.corr(y):.2f}, medians {x.median():.1f} and {y.median():.1f} cm")
        ax.scatter(x[~ok], y[~ok], s=26, c=COLOR_FAILURE, marker="x", linewidths=1.4, zorder=3,
                   label=f"failed ({(~ok).sum()})")
        ax.scatter(x[ok], y[ok], s=20, c=COLOR_SUCCESS, edgecolors="white", linewidths=0.5, zorder=2,
                   label=f"succeeded ({ok.sum()})")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("distance to the nearest\ndemonstration start (cm)", fontsize=8)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=8)
        ax.grid(True, lw=0.3, color="0.88")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper left", handletextpad=0.1, borderaxespad=0)
    axes[0, 0].set_ylabel("hand to blue cup when the\ngripper first closes (cm)", fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=250)
    result = {"near_cm": 100 * args.near, "rollouts": {label: by_distance(df, args.near) for label, df in runs.items()},
              "pairs": []}
    for label, r in result["rollouts"].items():
        print(f"{label}: median {r['median_cm']:.2f} cm; successes with the first grasp within {100 * args.near:g} cm "
              f"{r['within'][0]}/{r['within'][1]}, beyond {r['beyond'][0]}/{r['beyond'][1]}")
    for a, b in itertools.combinations(runs, 2):
        if pair := compare(runs[a], runs[b]):
            result["pairs"].append({"a": a, "b": b, **pair})
            print(f"{b} - {a}: {pair['median_difference_cm']:+.2f} cm [{pair['ci95_cm'][0]:.2f}, {pair['ci95_cm'][1]:.2f}], closer in "
                  f"{pair['closer']} of {pair['episodes']} episodes, sign test p = {pair['sign_test_p']:.2g}")
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"wrote {args.out} and {args.out.with_suffix('.json').name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
