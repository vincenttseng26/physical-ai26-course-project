#!/usr/bin/env python3
"""Recording attempts and rollouts in one view: where is the pink cup relative to the blue cup, and what failed?

One panel per CSV, all with the same axes. Accepts attempts_<label>.csv of attempt_starts.py (column `saved`) and
failure_modes_<label>.csv of failure_modes.py or episodes_<label>.csv of summarize_rollout.py (column `status`).
The failures per range of y_pink - y_blue are printed and written next to the figure as JSON.

Usage:
  python -I relative_position.py --out out/relative_position.png \\
      --panel "Iteration 2: recording" out/attempts_iteration_2.csv --panel "Iteration 2: evaluation" out/failure_modes_it2.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempt_starts import env_constants, failures_by_dy, format_by_dy  # noqa: E402
from summarize_rollout import COLOR_FAILURE, COLOR_SUCCESS, COUNTED  # noqa: E402


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "saved" in df:
        df["saved"] = df["saved"].astype(bool)
    elif "status" in df:
        df = df[df["status"].isin(COUNTED)].reset_index(drop=True)
        df["saved"] = df["status"] == "succeeded"
    else:
        raise SystemExit(f"{path} has neither a `saved` nor a `status` column")
    return df


def plot(panels: dict[str, pd.DataFrame], min_distance: float, path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(1.85 * len(panels), 2.35), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (label, df) in zip(axes[0], panels.items()):
        dx, dy = (100 * (df[f"pink_cup_{a}"] - df[f"blue_cup_{a}"]) for a in "xy")
        ax.add_patch(plt.Circle((0, 0), 100 * min_distance, color="0.92", lw=0, zorder=0))
        ax.axhline(0, color="0.8", lw=0.7, zorder=1)
        ok = df["saved"]
        good = ax.scatter(dx[ok], dy[ok], s=11, c=COLOR_SUCCESS, edgecolors="white", linewidths=0.4, zorder=2)
        bad = ax.scatter(dx[~ok], dy[~ok], s=20, c=COLOR_FAILURE, marker="x", linewidths=1.3, zorder=3)
        ax.set_title(f"{label}\n{(~ok).sum()} of {len(df)} failed", fontsize=8)
        ax.set(xlim=(0, 43), ylim=(-23, 23), aspect="equal", xticks=(0, 20, 40), yticks=(-20, -10, 0, 10, 20))
        ax.tick_params(labelsize=7, length=2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("y of pink minus y of blue (cm)", fontsize=7.5)
    fig.supxlabel("x of pink cup minus x of blue cup (cm)", fontsize=7.5)
    fig.legend([good, bad], ["success", "failure"], fontsize=7.5, loc="outside upper right", ncol=2, frameon=False,
               handletextpad=0.1, columnspacing=1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", nargs=2, action="append", required=True, metavar=("LABEL", "CSV"))
    ap.add_argument("--out", type=Path, default=Path("relative_position.png"))
    args = ap.parse_args(argv)
    panels = {label: load(Path(path)) for label, path in args.panel}
    plot(panels, env_constants()["CUP_MIN_DISTANCE"], args.out)
    result = {label: failures_by_dy(df) for label, df in panels.items()}
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for label, table in result.items():
        print(f"{label}\n{format_by_dy(table)}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
