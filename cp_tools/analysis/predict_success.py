#!/usr/bin/env python3
"""Success rate of a policy predicted from its planned grasps alone, before (or without) its rollout.

The planned grasps come from probe_offsets.py, run with one --policy per checkpoint and labels "<run>@<step>"; this uses
the last checkpoint of each run. A known run also has a rollout of that checkpoint. The prediction interpolates the
success rate linearly over the median distance between planned grasp and cup, between the two known runs next to it.
Beyond the known distances it takes the success rate of the nearest known run: the line through two neighbouring runs
can point either way there (0.67 and 0.69 cm gave 93 and 95 %). The range is the prediction plus or minus the largest
error that the same method makes when each known run is left out in turn.

Usage (general environment):
  python predict_success.py --plans outputs/analysis/probe_offsets_steps/probe_offsets.json \
      --known it2 outputs/rollout_record/act_it2/rollout.jsonl --known it3 outputs/rollout_record/act_it3/rollout.jsonl \
      --known it4 outputs/rollout_record/act_it4/rollout.jsonl --predict it4_s1002
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_training_runs import checkpoints, success_rate  # noqa: E402


def predict(distance: float, points: list[tuple[float, float]]) -> float:
    """Success (%) at a distance (cm) from (distance, success) points: linear between neighbours, constant beyond the ends."""
    xs, ys = np.array(sorted(points)).T
    return float(np.interp(distance, xs, ys))


def leave_one_out(known: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Error (points) of the prediction of each known run from all the others."""
    return {key: predict(x, [p for other, p in known.items() if other != key]) - y for key, (x, y) in known.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", type=Path, required=True)
    ap.add_argument("--known", nargs=2, action="append", default=[], metavar=("KEY", "ROLLOUT"))
    ap.add_argument("--predict", nargs="+", default=[], metavar="KEY")
    args = ap.parse_args(argv)
    if len(args.known) < 3:
        ap.error("give at least three --known runs")
    plans = json.loads(args.plans.read_text())

    def distance(key: str) -> float:
        return checkpoints(plans, key)[1][-1]  # median of the last checkpoint

    known = {}
    for key, rollout in args.known:
        rate = success_rate(rollout)
        if rate is None:
            raise SystemExit(f"error: no counted episode in {rollout}")
        known[key] = (distance(key), 100 * rate)
    errors = leave_one_out(known)
    for key, (x, y) in sorted(known.items(), key=lambda item: item[1]):
        print(f"{key}: planned grasps {x:.2f} cm, success {y:.0f} %; predicted from the others {y + errors[key]:.0f} % ({errors[key]:+.0f})")
    margin = max(abs(e) for e in errors.values())
    print(f"largest error with one run left out: {margin:.1f} points")
    for key in args.predict:
        y = predict(distance(key), list(known.values()))
        print(f"{key}: planned grasps {distance(key):.2f} cm -> predicted {y:.0f} % ({max(0.0, y - margin):.0f} to {min(100.0, y + margin):.0f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
