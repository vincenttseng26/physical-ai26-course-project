"""Audit a recorded Cup Stacking dataset against the *evaluation* success term.

The state machine saves an episode when the blue cup is within +-5 cm of the pink cup in x/y
(datagen/state_machine/cup_stacking.py, success_mask), without a height check.  The graded
success term (eval/cup_stacking_eval.py) is stricter: |dx|,|dy| <= 2 cm and dz in [0.08, 0.10] m.
This script reads the recorded object_position.* columns (parquet only, no video decoding) and
reports, per episode, whether the final frame satisfies the evaluation term.

With --max-stop N it also rejects episodes in which the gripper holds the lifted cup still for more than N frames.
ACT predicts 100 actions at a time. A policy trained on such a stop can predict 100 times "stay"; it then sees the same
images again and never goes on. Two rollouts of iteration 3 ended like that.

Usage (general env):
    uv run python cp_tools/audit_cup_stacking.py datasets/<user>/<repo> [--max-stop 30] [--json out.json]
Exit code 0 always; the list of failing episode indices is printed for lerobot-edit-dataset.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

XY_TOL = 0.02
Z_RANGE = (0.08, 0.10)
LIFTED = 0.05  # m above the table
SETTLED = 60  # frames; by then the cup stands on the table, and the gripper has not reached it yet
STILL = 0.0003  # m per frame; a slower cup stands still


def load_frames(root: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"no parquet files under {root}/data")
    cols = ["episode_index", "frame_index", "object_position.blue_cup", "object_position.pink_cup", "action"]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def longest_stop(blue: np.ndarray, closed: np.ndarray) -> int:
    """Most consecutive frames in which the closed gripper holds the lifted blue cup still."""
    speed = np.linalg.norm(np.diff(blue, axis=0, prepend=np.inf), axis=1)
    stopped = closed & (blue[:, 2] - blue[:SETTLED, 2].min() > LIFTED) & (speed < STILL)
    edges = np.flatnonzero(np.diff(stopped.astype(int), prepend=0, append=0))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("--max-stop", type=int, default=None, metavar="FRAMES",
                    help="also reject episodes in which the gripper holds the lifted cup still for longer")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    df = load_frames(args.dataset_root).sort_values(["episode_index", "frame_index"])
    rows = []
    for ep, g in df.groupby("episode_index"):
        blue = np.stack(g["object_position.blue_cup"].to_numpy())
        pink = np.stack(g["object_position.pink_cup"].to_numpy())
        closed = np.stack(g["action"].to_numpy())[:, 7] < 0
        if not (np.isfinite(blue).all() and np.isfinite(pink).all()):
            raise SystemExit(f"{args.dataset_root}: episode {ep} has cup positions that are not numbers")
        off = blue - pink
        last = off[-1]
        ok_last = bool(abs(last[0]) <= XY_TOL and abs(last[1]) <= XY_TOL and Z_RANGE[0] <= last[2] <= Z_RANGE[1])
        ok_any = np.all(np.abs(off[:, :2]) <= XY_TOL, axis=1) & (off[:, 2] >= Z_RANGE[0]) & (off[:, 2] <= Z_RANGE[1])
        rows.append({
            "episode": int(ep), "frames": int(len(g)),
            "final_dx": float(last[0]), "final_dy": float(last[1]), "final_dz": float(last[2]),
            "eval_success_final": ok_last,
            "eval_success_any_frame": bool(ok_any.any()),
            "first_eval_success_frame": int(np.argmax(ok_any)) if ok_any.any() else None,
            "longest_stop": longest_stop(blue, closed),
        })
    res = pd.DataFrame(rows)
    n = len(res)
    n_ok = int(res.eval_success_final.sum())
    print(f"{args.dataset_root}: {n} episodes, {n_ok} pass the eval success term at the final frame "
          f"({100.0 * n_ok / max(n, 1):.1f}%), {int(res.eval_success_any_frame.sum())} at any frame")
    print(res.describe().loc[["mean", "min", "max"], ["frames", "final_dx", "final_dy", "final_dz"]].round(4).to_string())
    bad = res.loc[~res.eval_success_final, "episode"].tolist()
    print("episodes failing the eval term:", bad)
    stops = res.longest_stop.sort_values(ascending=False)
    print(f"longest stop with the lifted cup in the gripper: median {stops.median():.0f} frames, highest {stops.head(8).tolist()}")
    stopped = [] if args.max_stop is None else res.loc[res.longest_stop > args.max_stop, "episode"].tolist()
    if args.max_stop is not None:
        print(f"episodes that stop for more than {args.max_stop} frames:", stopped)
        bad = sorted({*bad, *stopped})
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"dataset": args.dataset_root, "n": n, "n_pass": n_ok, "failing": bad,
                       "max_stop": args.max_stop, "stopped": stopped, "episodes": rows}, f, indent=1)


if __name__ == "__main__":
    main()
