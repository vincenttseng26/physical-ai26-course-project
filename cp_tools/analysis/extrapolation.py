#!/usr/bin/env python3
"""Where does the hand go when a cup starts outside the positions of the training data?

The known area of a cup is the rectangle that encloses its start positions in the training dataset. For every rollout
this measures, in the horizontal plane,
  * how far outside its known area the blue cup starts,
  * when the gripper closes for the first time: the distance from the hand to the cup, and to the position in the known
    area that is nearest to the cup's start,
  * if the cup was lifted and dropped: the distance from the last place where it was still lifted to the pink cup, and to
    the position in the known area that is nearest to the pink cup's start.
A policy that extrapolates keeps the first distance small. One that only interpolates stops at the edge of the known
area, and the distance to the cup grows by 1 cm per centimetre outside. That slope uses only rollouts with the cup more
than 1 cm outside, like the other numbers about them. With the others it would also contain the difference between inside
and outside, and look like growth where there is none.

It reads the csv files of failure_modes.py and the traces of rollout_record.py, prints a summary per policy and writes
extrapolation.json and the distances of every rollout (cm, extrapolation.csv). If two policies ran the same start states,
it also counts in how many of the rollouts with the cup more than 1 cm outside the hand of the second one is nearer to it.

Usage (one --policy per rollout):
  python -I extrapolation.py --policy "Iteration 1" failure_modes_it1.csv outputs/rollout_record/act_it1 \
      datasets/<user>/cupstack_it1 --out out/
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import dataset_starts  # noqa: E402

FAR = 0.01  # m outside the known area: far enough to tell its edge from the cup
LIFTED = 0.05  # m above the table, as in audit_cup_stacking.py
SETTLED = 60  # steps after the reset in which the cup falls the last centimetres onto the table


def nearest_known(starts: pd.DataFrame, cup: str, xy: np.ndarray) -> np.ndarray:
    """The point of the cup's known area that is nearest to xy."""
    area = starts[[f"{cup}_x", f"{cup}_y"]].to_numpy()
    return np.clip(xy, area.min(axis=0), area.max(axis=0))


def measure(row: pd.Series, trace: dict[str, np.ndarray], starts: pd.DataFrame) -> dict[str, float]:
    """The distances of one rollout (m); NaN where the rollout has no such event."""
    def distance(a, b) -> float:
        return float(np.linalg.norm(a - b))

    blue = np.array([row["blue_cup_x"], row["blue_cup_y"]])
    pink = np.array([row["pink_cup_x"], row["pink_cup_y"]])
    known = nearest_known(starts, "blue_cup", blue)
    result = dict.fromkeys(("to_cup", "to_known", "drop_to_pink", "drop_to_known"), float("nan"))
    result["outside"] = distance(blue, known)
    if np.isfinite(row["first_close_step"]):
        step = int(row["first_close_step"])
        hand = trace["hand"][step, :2]
        result |= {"to_cup": distance(hand, trace["blue_cup"][step, :2]), "to_known": distance(hand, known)}
    if row["mode"] == "dropped":
        height = trace["blue_cup"][:, 2]
        held = trace["blue_cup"][np.flatnonzero(height > height[:SETTLED].min() + LIFTED)[-1], :2]
        result |= {"drop_to_pink": distance(held, pink),
                   "drop_to_known": distance(held, nearest_known(starts, "pink_cup", pink))}
    return result


def slope_interval(x: np.ndarray, y: np.ndarray, draws: int = 10_000) -> list[float]:
    """95 % bootstrap interval of the least-squares slope of y over x (whole rollouts drawn with replacement)."""
    pick = np.random.default_rng(0).integers(0, len(x), (draws, len(x)))
    dx, dy = (v[pick] - v[pick].mean(axis=1, keepdims=True) for v in (np.asarray(x), np.asarray(y)))
    with np.errstate(divide="ignore", invalid="ignore"):  # a draw of one rollout only has no slope
        slopes = (dx * dy).sum(axis=1) / (dx**2).sum(axis=1)
    return [float(v) for v in np.nanpercentile(slopes, [2.5, 97.5])]


def nearer(first: pd.DataFrame, second: pd.DataFrame) -> tuple[int, int] | None:
    """(rollouts in which the hand of the second policy is nearer to the cup, rollouts with the cup more than FAR outside
    the known area of both)."""
    starts = ["blue_cup_x", "blue_cup_y", "pink_cup_x", "pink_cup_y"]
    both = first.merge(second, on="episode", suffixes=("", "_2"))
    if len(both) != len(first) or len(both) != len(second):
        return None
    if not np.allclose(both[starts], both[[f"{s}_2" for s in starts]], atol=1e-4):
        return None
    both = both[(both[["outside", "outside_2"]].min(axis=1) > FAR)].dropna(subset=["to_cup", "to_cup_2"])
    return int((both["to_cup_2"] < both["to_cup"]).sum()), len(both)


def summarize(df: pd.DataFrame) -> dict:
    """Numbers of one policy (cm)."""
    closed = df.dropna(subset=["to_cup"])[["outside", "to_cup", "to_known"]] * 100
    far = closed[closed["outside"] > FAR * 100]
    report = {"rollouts": len(df), "gripper closed": len(closed), "cup outside by more than 1 cm": len(far)}
    if len(far):
        slope, offset = np.polyfit(far["outside"], far["to_cup"], 1)
        report |= {
            "farthest outside": float(far["outside"].max()),
            "distance to the cup per cm outside": float(slope),
            "95 % interval": slope_interval(far["outside"].to_numpy(), far["to_cup"].to_numpy()),
            "distance to the cup at the edge": float(offset),
            "r2": float(np.corrcoef(far["outside"], far["to_cup"])[0, 1] ** 2),
            "hand nearer to the known area than to the cup": int((far["to_known"] < far["to_cup"]).sum()),
            "median distance to the cup": float(far["to_cup"].median()),
            "median distance to the known area": float(far["to_known"].median())}
    dropped = df.dropna(subset=["drop_to_pink"]) * 100
    if len(dropped):
        report |= {"dropped": len(dropped),
                   "dropped nearer to the known area than to the pink cup":
                       int((dropped["drop_to_known"] < dropped["drop_to_pink"]).sum()),
                   "distance to the pink cup when dropped": [float(dropped["drop_to_pink"].min()),
                                                            float(dropped["drop_to_pink"].max())]}
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", nargs=4, action="append", required=True, metavar=("LABEL", "CSV", "TRACES", "DATASET"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args(argv)
    report, tables = {}, {}
    for label, csv, traces, dataset in args.policy:
        rows, starts = pd.read_csv(csv), dataset_starts(Path(dataset))
        rows = rows[rows["status"].isin(("succeeded", "failed"))]
        measured = []
        for _, row in rows.iterrows():
            with np.load(Path(traces) / f"ep_{int(row['episode']):03d}.npz") as trace:
                measured.append(measure(row, trace, starts))
        keep = ["episode", "status", "mode", "blue_cup_x", "blue_cup_y", "pink_cup_x", "pink_cup_y"]
        tables[label] = pd.concat([rows[keep].reset_index(drop=True), pd.DataFrame(measured)], axis=1)
        report[label] = summarize(tables[label])
        print(label)
        for name, value in report[label].items():
            values = value if isinstance(value, list) else [value]
            print(f"  {name}: " + " to ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in values))
    pairs = {}
    for a, b in itertools.combinations(tables, 2):
        count = nearer(tables[a], tables[b])
        if count and count[1]:
            pairs[f"{b} nearer to the cup than {a}"] = count
            print(f"{b} nearer to the cup than {a}: {count[0]} of {count[1]}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extrapolation.json").write_text(json.dumps(report | {"pairs": pairs}, indent=2))
    distances = ["outside", "to_cup", "to_known", "drop_to_pink", "drop_to_known"]
    table = pd.concat([t.assign(policy=label) for label, t in tables.items()])
    table[distances] = (table[distances] * 100).round(3)
    table.to_csv(args.out / "extrapolation.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
