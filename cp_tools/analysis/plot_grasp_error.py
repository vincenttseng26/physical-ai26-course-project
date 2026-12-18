#!/usr/bin/env python3
"""Does the policy miss the cup where the training data have no nearby demonstration?

One panel per rollout, from the CSV files that failure_modes.py writes with --dataset. Every mark is an episode:
x is the distance from the blue cup's start to the nearest blue-cup start in the training data, y the horizontal
distance between hand and blue cup when the policy first closes the gripper. The correlation of the two is printed.

Usage:
  python -I plot_grasp_error.py failure_modes_it1.csv failure_modes_it2.csv --labels "iteration 1" "iteration 2" \
      --out grasp_error.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_rollout import COLOR_FAILURE, COLOR_SUCCESS  # noqa: E402


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"nearest_demo_start", "grasp_error_xy", "status"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: no column {', '.join(sorted(missing))}; run failure_modes.py with --dataset")
    never = df["grasp_error_xy"].isna()
    if never.any():
        print(f"{path}: {never.sum()} episode(s) in which the gripper never closed are not shown")
    return df[~never]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("grasp_error.png"))
    args = ap.parse_args(argv)
    if len(args.labels) != len(args.csv):
        ap.error("one label per csv file")

    fig, axes = plt.subplots(1, len(args.csv), figsize=(2.9 * len(args.csv), 2.9), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, path, label in zip(axes[0], args.csv, args.labels):
        df = load(path)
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
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
