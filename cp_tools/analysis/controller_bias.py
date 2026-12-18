#!/usr/bin/env python3
"""Which start positions survive the state machine?  Compares saved episodes of two recordings.

For every dataset: saved episodes, their start positions and durations, and how many have the blue cup
in the far half of its sampling box (larger y = farther from the robot base at (9.0, 6.0)).

Usage: python -I controller_bias.py <dataset_root>... [--y-mid 6.48]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_XY = np.array([9.0, 6.0])


def starts(root: Path) -> pd.DataFrame:
    cols = ["episode_index", "frame_index", "object_position.blue_cup", "object_position.pink_cup"]
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root}/data")
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"])
    g = df.groupby("episode_index")
    first = g.first()
    blue = np.stack(first["object_position.blue_cup"].to_numpy())[:, :2]
    pink = np.stack(first["object_position.pink_cup"].to_numpy())[:, :2]
    return pd.DataFrame({
        "blue_x": blue[:, 0], "blue_y": blue[:, 1], "pink_x": pink[:, 0], "pink_y": pink[:, 1],
        "base_to_blue": np.linalg.norm(blue - BASE_XY, axis=1),
        "carry": np.linalg.norm(blue - pink, axis=1),
        "frames": g.size().to_numpy(),
    }, index=first.index)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--y-mid", type=float, default=6.48, help="centre of the blue cup's box (default: v1 and eval)")
    a = ap.parse_args()
    for root in a.roots:
        s = starts(root)
        far = int((s.blue_y > a.y_mid).sum())
        print(f"\n{root.name}: {len(s)} saved, blue cup in the far half (y > {a.y_mid}): {far}/{len(s)}")
        print(s.describe().loc[["min", "mean", "max"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
