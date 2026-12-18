#!/usr/bin/env python3
"""Classify how rollout episodes end, from the traces written by cp_tools/rollout_record.py.

Modes (checked in this order; heights are relative to the blue cup's resting height on the table):
  success            the graded success term held (status in the rollout log)
  cup untouched      never lifted 5 cm, and moved less than 2 cm horizontally
  cup pushed         never lifted 5 cm, but moved 2 cm or more
  held at time-out   lifted, and at the last step still 2 cm or more up with the gripper closed near it
  placed off target  lifted, and at the last step resting on the pink cup outside the graded tolerance
  dropped            lifted, and at the last step anywhere else

It also counts in how many episodes the first grasp missed the cup, i.e. the gripper closed more than once before it
lifted the cup or never lifted it, and how many of these still succeeded. And it reports the grasp error: the horizontal distance between hand and blue cup when the policy
first commands the gripper to close, and its relation to the distance from the episode's blue-cup start
position to the nearest demonstration start position (--dataset), and the failures by relative position of the two
cups, in the same ranges as attempt_starts.py uses for the failed recording attempts.

Usage:
  python -I failure_modes.py rollout.jsonl outputs/rollout_record/act_it1 --label it1 --out out/ \
      [--dataset datasets/<user>/cupstack_it1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attempt_starts import failures_by_dy, format_by_dy  # noqa: E402
from summarize_rollout import COUNTED, load_log  # noqa: E402

MODES = ("success", "cup untouched", "cup pushed", "held at time-out", "placed off target", "dropped")
LIFT = 0.05
PUSH = 0.02
HELD = 0.02
NEAR_HAND = 0.15
ON_PINK_XY = 0.06
ON_PINK_Z = 0.04


def analyse(trace) -> dict:
    """Mode of a failed episode plus the quantities it is based on."""
    blue, pink, hand = (np.asarray(trace[k], dtype=float) for k in ("blue_cup", "pink_cup", "hand"))
    closed = np.asarray(trace["action"])[:, 7] < 0
    rest = float(np.median(blue[: min(30, len(blue)), 2]))  # the hand is still far away in the first 0.5 s
    height = blue[:, 2] - rest
    near = np.linalg.norm(hand - blue, axis=1) < NEAR_HAND
    up = (height >= LIFT) & near
    lifted = bool(up.any())
    closings = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    moved = float(np.linalg.norm(blue[:, :2] - blue[0, :2], axis=1).max())
    to_pink = float(np.linalg.norm(blue[-1, :2] - pink[-1, :2]))
    if not lifted:
        mode = "cup pushed" if moved >= PUSH else "cup untouched"
    elif height[-1] >= HELD and closed[-1] and near[-1]:
        mode = "held at time-out"
    elif to_pink <= ON_PINK_XY and height[-1] >= ON_PINK_Z:
        mode = "placed off target"
    else:
        mode = "dropped"
    first_close = int(np.argmax(closed)) if closed.any() else None
    return {
        "mode": mode,
        "lifted": lifted,
        # before the cup is lifted; row k holds the state before action k
        "grasps": int((closings < np.argmax(up)).sum()) if lifted else len(closings),
        "steps": len(blue),
        "blue_moved_xy": moved,
        "pink_moved_xy": float(np.linalg.norm(pink[:, :2] - pink[0, :2], axis=1).max()),
        "final_blue_height": float(height[-1]),
        "final_xy_to_pink": to_pink,
        "first_close_step": first_close,
        "grasp_error_xy": None if first_close is None
        else float(np.linalg.norm(hand[first_close, :2] - blue[first_close, :2])),
    }


def nearest_start(df: pd.DataFrame, dataset: Path) -> pd.Series:
    from paired_compare import dataset_starts
    demo = dataset_starts(dataset)[["blue_cup_x", "blue_cup_y"]].to_numpy()
    xy = df[["blue_cup_x", "blue_cup_y"]].to_numpy()
    return pd.Series(np.linalg.norm(xy[:, None] - demo[None], axis=2).min(axis=1), index=df.index)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    ap.add_argument("--dataset", type=Path, help="training dataset, for the distance to the nearest demonstration")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    _, df = load_log(args.log)
    df = df[df["status"].isin(COUNTED)].reset_index(drop=True)
    rows = []
    for rec in df.itertuples():
        path = args.traces / f"ep_{int(rec.episode):03d}.npz"
        if not path.exists():
            raise SystemExit(f"missing trace {path}")
        with np.load(path) as trace:
            start = trace["blue_cup"][0, :2]
            if np.abs(start - [rec.blue_cup_x, rec.blue_cup_y]).max() > 2e-3:
                raise SystemExit(f"{path} does not belong to this log (different start position)")
            if bool(trace["terminated"]) != (rec.status == "succeeded"):
                raise SystemExit(f"{path}: outcome differs from the log")
            row = analyse(trace)
        if rec.status == "succeeded":
            row["mode"] = "success"
        rows.append(row)
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)
    if args.dataset:
        df["nearest_demo_start"] = nearest_start(df, args.dataset)

    counts = {m: int((df["mode"] == m).sum()) for m in MODES}
    result = {"label": args.label, "log": str(args.log), "n": len(df), "modes": counts,
              "grasp_error_xy_median": {m: (None if g["grasp_error_xy"].dropna().empty
                                            else float(g["grasp_error_xy"].astype(float).median()))
                                        for m, g in df.groupby("mode")}}
    print(f"{args.label}: {len(df)} episodes")
    for mode in MODES:
        med = result["grasp_error_xy_median"].get(mode)
        print(f"  {mode:<18} {counts[mode]:>4}" + (f"   median grasp error {100 * med:.1f} cm" if med is not None else ""))
    missed = df[(df["grasps"] > 1) | ~df["lifted"].astype(bool)]
    result["first_grasp_missed"] = {"episodes": len(missed), "succeeded": int((missed["mode"] == "success").sum())}
    print(f"  the first grasp missed the cup in {len(missed)} episodes; "
          f"{result['first_grasp_missed']['succeeded']} of them succeeded")
    result["failures_by_dy"] = failures_by_dy(df.assign(saved=df["mode"] == "success"))
    print(format_by_dy(result["failures_by_dy"]))
    if args.dataset:
        lifted = df["lifted"].astype(bool)
        result["nearest_demo_start_median"] = {"lifted": float(df.loc[lifted, "nearest_demo_start"].median()),
                                               "not lifted": float(df.loc[~lifted, "nearest_demo_start"].median())}
        print(f"  median distance to the nearest demonstration start: lifted "
              f"{100 * result['nearest_demo_start_median']['lifted']:.1f} cm, not lifted "
              f"{100 * result['nearest_demo_start_median']['not lifted']:.1f} cm")
    df.to_csv(args.out / f"failure_modes_{args.label}.csv", index=False)
    (args.out / f"failure_modes_{args.label}.json").write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
