#!/usr/bin/env python3
"""How far does the prediction follow the images, and how far the arm's own joint angles? One line per policy.

Reads the JSON files that probe_policy.py writes (question 2) and takes the last checkpoint of each file. 100 % means that
the predicted hand position follows the images alone, 0 % that it follows the joint state alone. Bars: 95 % bootstrap interval.

Usage:
  python -I plot_probe.py --probe "Iteration 2" outputs/analysis/probe_it2.json --probe "Iteration 4" outputs/analysis/probe_it4.json \\
      --out outputs/analysis/probe.png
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_train_loss import RUN_COLORS  # noqa: E402


def last_checkpoint(path: Path) -> dict[int, tuple[float, float, float]]:
    """Step of the episode -> share of the images and its interval, in percent."""
    results = json.loads(path.read_text())
    steps = {int(next(p for p in reversed(Path(name).parts) if p.isdigit())): r for name, r in results.items()}
    images = steps[max(steps)]["images"]
    return {int(step): tuple(100 * v for v in (r["images"], *r["ci"])) for step, r in sorted(images.items(), key=lambda kv: int(kv[0]))}


def plot(data: dict[str, dict[int, tuple[float, float, float]]], path: Path, colors: dict[str, str]) -> None:
    fig, ax = plt.subplots(figsize=(2.35, 2.7), layout="constrained")
    for k, (label, shares) in enumerate(data.items()):
        x = np.array(list(shares)) + 3 * (k - (len(data) - 1) / 2)  # side by side, so that the bars do not cover each other
        y, low, high = np.array(list(shares.values())).T
        ax.errorbar(x, y, yerr=(y - low, high - y), color=colors[label], lw=1.8, marker="o", ms=4, elinewidth=1, label=label)
    ax.set(ylim=(0, 105), xlim=(-12, 216), xticks=sorted({s for shares in data.values() for s in shares}))
    ax.set_xlabel("step of the episode", fontsize=8)
    ax.set_ylabel("prediction follows the images (%)", fontsize=8)
    ax.set_title("Images against joint state", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, axis="y", lw=0.3, color="0.88")
    ax.spines[["top", "right"]].set_visible(False)
    if len(data) > 1:
        ax.legend(fontsize=7, frameon=False, loc="lower left", handlelength=1.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", nargs=2, action="append", required=True, metavar=("LABEL", "JSON"))
    ap.add_argument("--out", type=Path, default=Path("analysis_out/probe.png"))
    args = ap.parse_args(argv)
    data = {label: last_checkpoint(Path(path)) for label, path in args.probe}
    # the colour of an iteration is the same in every figure: "Iteration 2" is the second colour, whatever else is shown
    numbers = [int(label.split()[-1]) if label.split()[-1].isdigit() else k + 1 for k, label in enumerate(data)]
    plot(data, args.out, {label: RUN_COLORS[(n - 1) % len(RUN_COLORS)] for label, n in zip(data, numbers)})
    for label, shares in data.items():
        print(f"{label}: " + ", ".join(f"step {s}: {y:.0f} % [{lo:.0f}, {hi:.0f}]" for s, (y, lo, hi) in shares.items()))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
