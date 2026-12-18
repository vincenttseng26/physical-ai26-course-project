#!/usr/bin/env python3
"""Start positions of every attempt of a v1 or v2 recording, also of the failed ones that were not saved.

The cup positions are drawn from PyTorch's global CUDA generator, seeded with generate.py's --seed; the only other
draw per attempt is the gripper yaw of the state machine. This script repeats the draws (no simulator) and marks
an attempt as saved if it is the start of the next saved episode. It stops with an error unless every saved
episode is found, in order, with one common shift (after a reset the cups settle by a few mm, always the same).

It writes the attempts (attempts_<label>.csv, plotted by relative_position.py) and the failures by relative position of
the cups (attempt_starts.json). Attempts with the same seed and number start from the same positions, so each group
is also compared with the one before it on the attempts they share (exact McNemar test). Needs an NVIDIA GPU, because the CPU generator gives other numbers, and
recordings made in one run (no --resume) with --num_envs 1.

Usage: one --recording per group, each with one or more SEED:ATTEMPTS:DATASET
  python -I attempt_starts.py --out out/ \
      --recording "iteration 2" 3:80:datasets/<user>/cupstack_it2_wide_a 4:80:datasets/<user>/cupstack_it2_wide_b
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import dataset_starts, mcnemar_exact  # noqa: E402

ENV_CFG = (Path(__file__).resolve().parents[2]
           / "packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_wide_env_cfg.py")
COLUMNS = ["blue_cup_x", "blue_cup_y", "pink_cup_x", "pink_cup_y"]
MAX_RETRIES = 5  # default of randomize_objects_apart
SETTLE = 0.008  # m, upper limit for the shift of a cup between the reset and the first saved frame
EXACT = 1e-4  # m, after removing the common shift; a wrong match goes unnoticed only within this distance
DY_BINS = (-np.inf, -0.10, -0.05, 0.05, np.inf)  # m, y_pink - y_blue; the robot stands at small y


def env_constants(path: Path = ENV_CFG) -> dict:
    """The literal module constants of the recording task, read without importing Isaac Lab."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return {k: found[k] for k in ("BLUE_CUP_NOMINAL_POS", "PINK_CUP_NOMINAL_POS", "CUP_XY_OFFSET_RANGE",
                                  "CUP_MIN_DISTANCE")}


def replay_starts(seed: int, attempts: int, cfg: dict) -> np.ndarray:
    """(attempts, 4): blue x, y and pink x, y at the reset of every attempt."""
    import torch

    device = "cuda:0"
    low, high = (torch.tensor([v, v, 0, 0, 0, 0], device=device) for v in cfg["CUP_XY_OFFSET_RANGE"])
    nominal = [torch.tensor(cfg[k][:2], device=device) for k in ("BLUE_CUP_NOMINAL_POS", "PINK_CUP_NOMINAL_POS")]
    torch.manual_seed(seed)
    starts = []
    for _ in range(attempts):
        for _ in range(MAX_RETRIES + 1):  # reset_objects_apart: both cups again while they are too close
            cups = [pos + (torch.rand(1, 6, device=device) * (high - low) + low)[0, :2] for pos in nominal]
            if torch.linalg.norm(cups[0] - cups[1]) >= cfg["CUP_MIN_DISTANCE"]:
                break
        starts.append(torch.cat(cups).tolist())
        torch.empty(1, device=device).uniform_()  # gripper yaw, drawn in the first step of the attempt
    return np.array(starts)


def match_saved(starts: np.ndarray, saved: np.ndarray) -> np.ndarray:
    """Which attempts were saved. Raises if the saved episodes are not a subsequence of the attempts."""
    ok = np.zeros(len(starts), bool)
    for i, start in enumerate(starts):
        n = ok.sum()
        ok[i] = n < len(saved) and np.abs(saved[n] - start).max() <= SETTLE
    if ok.sum() != len(saved):
        raise ValueError(f"only {ok.sum()} of {len(saved)} saved episodes match the replayed attempts")
    shift = saved - starts[ok]
    residual = np.abs(shift - shift.mean(axis=0)).max()
    if residual > EXACT:
        raise ValueError(f"saved episodes deviate from the replayed attempts by up to {1000 * residual:.2f} mm")
    return ok


def failures_by_dy(df: pd.DataFrame) -> list[dict]:
    """Failed and total attempts per range of y_pink - y_blue; None stands for an open end."""
    dy = df["pink_cup_y"] - df["blue_cup_y"]
    return [{"from_m": lo if np.isfinite(lo) else None, "to_m": hi if np.isfinite(hi) else None,
             "failed": int((~df["saved"] & m).sum()), "attempts": int(m.sum())}
            for lo, hi in zip(DY_BINS[:-1], DY_BINS[1:]) for m in [(dy >= lo) & (dy < hi)]]


def format_by_dy(table: list[dict]) -> str:
    lines = []
    for row in table:
        rate = f"{row['failed'] / row['attempts']:.0%}" if row["attempts"] else "-"
        lo, hi = ("" if row[k] is None else f"{100 * row[k]:.0f}" for k in ("from_m", "to_m"))
        lines.append(f"  y_pink - y_blue {lo:>4} .. {hi:>4} cm: {row['failed']:2d} of {row['attempts']:3d} failed ({rate})")
    return "\n".join(lines)


def compare_shared(before: pd.DataFrame, now: pd.DataFrame) -> dict | None:
    """Saved episodes of two groups on the attempts they share (same seed and attempt number)."""
    both = before.merge(now, on=["seed", "attempt"], suffixes=("_before", "_now"), validate="one_to_one")
    if both.empty:
        return None
    gap = max(np.abs(both[f"{c}_before"] - both[f"{c}_now"]).max() for c in COLUMNS)
    if gap > EXACT:
        raise ValueError(f"shared attempts start up to {1000 * gap:.2f} mm apart")
    a, b = both["saved_before"], both["saved_now"]
    only_before, only_now = int((a & ~b).sum()), int((b & ~a).sum())
    return {"attempts": len(both), "saved_before": int(a.sum()), "saved_now": int(b.sum()),
            "only_before": only_before, "only_now": only_now, "mcnemar_p": mcnemar_exact(only_before, only_now)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", nargs="+", action="append", required=True, metavar="ARG",
                    help="label, then one or more SEED:ATTEMPTS:DATASET")
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    args = ap.parse_args(argv)
    cfg = env_constants()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, result = {}, {}
    for label, *parts in args.recording:
        frames = []
        for part in parts:
            seed, attempts, dataset = part.split(":", 2)
            starts = replay_starts(int(seed), int(attempts), cfg)
            ok = match_saved(starts, dataset_starts(Path(dataset))[COLUMNS].to_numpy(float))
            frames.append(pd.DataFrame(starts, columns=COLUMNS).assign(
                recording=Path(dataset).name, seed=int(seed), attempt=range(1, len(starts) + 1), saved=ok))
        df = groups[label] = pd.concat(frames, ignore_index=True)
        table = failures_by_dy(df)
        result[label] = {"attempts": len(df), "saved": int(df["saved"].sum()), "failures_by_dy": table}
        df.to_csv(args.out / f"attempts_{label.replace(' ', '_')}.csv", index=False)
        print(f"{label}: {int(df['saved'].sum())} of {len(df)} attempts saved")
        print(format_by_dy(table))
    for before, now in zip(list(groups), list(groups)[1:]):
        if shared := compare_shared(groups[before], groups[now]):
            result[now]["shared_with_previous"] = {"previous": before, **shared}
            print(f"{shared['attempts']} shared attempts: {before} saved {shared['saved_before']}, {now} saved "
                  f"{shared['saved_now']} (only the first {shared['only_before']}, only the second "
                  f"{shared['only_now']}, exact McNemar p = {shared['mcnemar_p']:.2g})")
    (args.out / "attempt_starts.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"wrote {args.out / 'attempt_starts.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
