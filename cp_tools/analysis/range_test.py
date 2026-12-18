#!/usr/bin/env python3
"""Success inside and outside the start positions of the demonstrations.

Meant for rollouts of cp_tools/eval/cup_stacking_range_eval.py. The demonstrations of iterations 2 and 3 cover a square
of +-11 cm around the nominal position of each cup (read from the recording task). For every log this reports the
success rate with its 95 % Wilson interval
  * by which cup starts outside its square, and
  * by how far outside it starts (the larger excess of the two cups, measured along x or y).
It writes range_<label>.csv (one row per episode), range_test.json and a figure with one row of panels per log.

Usage:
  python -I range_test.py it2.jsonl it3.jsonl --labels "Iteration 2" "Iteration 3" --out out/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempt_starts import env_constants  # noqa: E402
from summarize_rollout import COLOR_FAILURE, COLOR_SUCCESS, COUNTED, OBJECTS, fmt_rate, load_log, rate  # noqa: E402

PUBLIC_OFFSET = 0.10  # m, eval/cup_stacking_eval.py
EXCESS_BINS = (0.0, 0.02, np.inf)  # m outside the square


def add_excess(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """How far each cup starts outside its square (0 inside), and the larger of the two."""
    limit = cfg["CUP_XY_OFFSET_RANGE"][1]
    df = df.copy()
    for cup in OBJECTS:
        nominal = cfg[f"{cup.upper()}_NOMINAL_POS"]
        offset = np.maximum((df[f"{cup}_x"] - nominal[0]).abs(), (df[f"{cup}_y"] - nominal[1]).abs())
        df[f"{cup}_excess"] = (offset - limit).clip(lower=0.0)
    df["excess"] = df[[f"{cup}_excess" for cup in OBJECTS]].max(axis=1)
    return df


def tables(df: pd.DataFrame) -> dict[str, dict]:
    ok, blue, pink = df["succeeded"], df["blue_cup_excess"] > 0, df["pink_cup_excess"] > 0
    groups = {"both cups inside": ~blue & ~pink, "only blue cup outside": blue & ~pink,
              "only pink cup outside": ~blue & pink, "both cups outside": blue & pink}
    for lo, hi in zip(EXCESS_BINS[:-1], EXCESS_BINS[1:]):
        name = f"up to {100 * hi:.0f} cm outside" if np.isfinite(hi) else f"more than {100 * lo:.0f} cm outside"
        groups[name] = (df["excess"] > lo) & (df["excess"] <= hi)
    return {"all episodes": rate(int(ok.sum()), len(df))} | {k: rate(int(ok[m].sum()), int(m.sum())) for k, m in groups.items()}


def plot(runs: dict[str, pd.DataFrame], cfg: dict, path: Path) -> None:
    fig, axes = plt.subplots(len(runs), 2, figsize=(6.6, 3.0 * len(runs)), squeeze=False, layout="constrained")
    limit = cfg["CUP_XY_OFFSET_RANGE"][1]
    for row, (label, df) in zip(axes, runs.items()):
        for ax, cup in zip(row, OBJECTS):
            x0, y0 = cfg[f"{cup.upper()}_NOMINAL_POS"][:2]
            for half, style in ((limit, "-"), (PUBLIC_OFFSET, ":")):
                ax.add_patch(plt.Rectangle((-100 * half, -100 * half), 200 * half, 200 * half, fill=False, ls=style,
                                           lw=1.0, ec="0.35", zorder=1))
            dx, dy, ok = 100 * (df[f"{cup}_x"] - x0), 100 * (df[f"{cup}_y"] - y0), df["succeeded"]
            ax.scatter(dx[ok], dy[ok], s=24, c=COLOR_SUCCESS, edgecolors="white", linewidths=0.6, zorder=2,
                       label=f"success ({ok.sum()})")
            ax.scatter(dx[~ok], dy[~ok], s=34, c=COLOR_FAILURE, marker="x", linewidths=1.6, zorder=3,
                       label=f"failure ({(~ok).sum()})")
            ax.set_title(f"{label}: {cup.replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("offset from the nominal position, x (cm)", fontsize=8)
            ax.set(xlim=(-16, 16), ylim=(-16, 16), aspect="equal", xticks=range(-15, 16, 5), yticks=range(-15, 16, 5))
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("y (cm)", fontsize=8)
        row[1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    args = ap.parse_args(argv)
    labels = args.labels or [p.stem for p in args.logs]
    if len(labels) != len(args.logs):
        ap.error("--labels needs one label per log")
    cfg = env_constants()
    args.out.mkdir(parents=True, exist_ok=True)
    runs, result = {}, {}
    for path, label in zip(args.logs, labels):
        _, df = load_log(path)
        df = df[df["status"].isin(COUNTED)].reset_index(drop=True)
        if df.empty:
            ap.error(f"{path} has no finished episodes")
        df["succeeded"] = df["status"] == "succeeded"
        df = runs[label] = add_excess(df, cfg)
        result[label] = {"log": str(path), **tables(df)}
        df.to_csv(args.out / f"range_{label.replace(' ', '_')}.csv", index=False)
        print(label)
        for name, r in tables(df).items():
            print(f"  {name:<26} {fmt_rate(r)}")
    (args.out / "range_test.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    plot(runs, cfg, args.out / "range_test.png")
    print(f"wrote {args.out / 'range_test.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
