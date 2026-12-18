#!/usr/bin/env python3
"""Which shift does a policy fail on: new cup positions or new lighting?

Compares four rollouts of one policy that was trained on iteration 1's narrow recording:
  --neither    the recording task itself (HCIS-CupStacking-SingleArm-v0)
  --lighting   cp_tools/eval/cup_stacking_one_axis_eval.py with EVAL_SHIFT=lighting
  --positions  the same file with EVAL_SHIFT=positions
  --both       the public evaluation
Before it reports anything it checks the logs: same policy and seed, the factor that must stay in the recorded range
does, and the other one and the wording are the same in every episode as in the public evaluation. It prints the success
rates with their 95 % Wilson intervals and writes one_axis.json. The rates of the two one-axis tests and "both, shared
episodes" are over the episodes that both tests have.

Usage:
  python -I one_axis.py --neither a.jsonl --lighting b.jsonl --positions c.jsonl --both d.jsonl --out out/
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
from summarize_rollout import COUNTED, OBJECTS, fmt_rate, load_log, rate  # noqa: E402

TASK_FILE = Path(__file__).resolve().parents[1] / "eval/cup_stacking_one_axis_eval.py"
GROUPS = ("neither", "lighting", "positions", "both")
POSITIONS = [f"{cup}_{axis}" for cup in OBJECTS for axis in "xy"]
LIGHTING = ["intensity", "color_temperature"]
TOLERANCE = 1e-3  # m, K and intensity units: the simulator stores 32-bit numbers


def recorded_ranges(path: Path = TASK_FILE) -> dict[str, tuple[float, float]]:
    """The recording's range of every factor, read from the task file without importing Isaac Lab."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        name = getattr(node.targets[0], "id", "") if isinstance(node, ast.Assign) else ""
        if name.startswith("RECORDED_"):
            found[name] = ast.literal_eval(node.value)
    ranges = {f"{cup}_{axis}": lim for cup, area in found["RECORDED_POSITIONS"].items() for axis, lim in area.items()}
    return ranges | {name: found["RECORDED_LIGHTING"][f"{name}_range"] for name in LIGHTING}


def check(logs: dict[str, tuple[dict, pd.DataFrame]], ranges: dict[str, tuple[float, float]]) -> None:
    """Stop unless the four logs differ only in the factors they are meant to differ in."""
    for key in ("seed", "checkpoint", "episode_length_s", "num_envs"):
        values = {name: head.get(key) for name, (head, _) in logs.items()}
        if len(set(map(str, values.values()))) > 1:
            raise SystemExit(f"not comparable: {key} differs: {values}")
    for name, kept in (("neither", POSITIONS + LIGHTING), ("lighting", POSITIONS), ("positions", LIGHTING)):
        for factor in kept:
            low, high = ranges[factor]
            if not logs[name][1][factor].between(low - TOLERANCE, high + TOLERANCE).all():
                raise SystemExit(f"{name}: {factor} leaves the recorded range {low} to {high}")
    public = logs["both"][1].set_index("episode")
    for name, same in (("lighting", LIGHTING), ("positions", POSITIONS)):
        run = logs[name][1].set_index("episode")
        if not run.index.isin(public.index).all():
            raise SystemExit(f"{name}: has episodes that the public evaluation lacks")
        difference = np.abs(run[same].to_numpy() - public.loc[run.index, same].to_numpy()).max()
        if not difference <= TOLERANCE:
            raise SystemExit(f"{name}: {', '.join(same)} differ from the public evaluation by up to {difference}")
        if not (run["instruction"] == public.loc[run.index, "instruction"]).all():
            raise SystemExit(f"{name}: the wording differs from the public evaluation")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in GROUPS:
        ap.add_argument(f"--{name}", type=Path, required=True, metavar="LOG")
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args(argv)

    logs = {}
    for name in GROUPS:
        head, df = load_log(getattr(args, name))
        logs[name] = (head, df[df["status"].isin(COUNTED)])
        if logs[name][1].empty:
            raise SystemExit(f"{getattr(args, name)}: no counted episodes")
    check(logs, recorded_ranges())

    def result(df: pd.DataFrame) -> dict:
        return rate(int((df["status"] == "succeeded").sum()), len(df))

    tables = {name: df for name, (_, df) in logs.items()}
    shared = set(tables["lighting"]["episode"]) & set(tables["positions"]["episode"])
    if not shared:
        raise SystemExit("the two one-axis tests have no episode in common")
    for name in ("lighting", "positions"):
        tables[name] = tables[name][tables[name]["episode"].isin(shared)]
    tables["both, shared episodes"] = tables["both"][tables["both"]["episode"].isin(shared)]
    report = {name: result(df) for name, df in tables.items()}
    print("factors outside the recorded range: successful rollouts")
    for name, r in report.items():
        print(f"  {name:22s} {fmt_rate(r)}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "one_axis.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
