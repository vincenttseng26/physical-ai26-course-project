"""Check a recorded Cube Sorting dataset: every episode solved, colors constant, no standstill, combinations balanced.

    uv run python cp_tools/audit_cube_sorting.py datasets/<HF_USER>/cubesort_d1 --combinations 3 --episodes 180

Exits with 1 when an episode ends at the wrong place or its cube changes color, when a combination is missing or added, or when
more than --missing episodes are unsaved or contain a standstill (one limit for both together).
"""
import argparse
import glob
import sys
from collections import Counter

import numpy as np
import pandas as pd

COLORS = ("red", "green", "blue")
SLOTS = ("left", "middle", "right")
STACKED_HEIGHT, HEIGHT_TOLERANCE, XY_TOLERANCE = 0.0275, 0.005, 0.04  # as in cube_sorting_env_cfg.py


def combination(row) -> tuple[int, int]:
    """(color of the cube, slot of the platform of that color), read from the recorded colors and positions."""
    color = int(np.argmax(row["object_color.cube"]))
    x = [row[f"object_position.{c}_platform"][0] for c in COLORS]
    return color, int(np.argsort(np.argsort(x))[color])


def longest_stop(states: np.ndarray, still: float = 2e-4) -> int:
    """Longest run of frames in which no arm joint moves more than ``still`` rad."""
    longest = run = 0
    for moved in np.abs(np.diff(states[:, :7], axis=0)).max(axis=1) > still:
        run = 0 if moved else run + 1
        longest = max(longest, run)
    return longest


def accepted(total: int, wrong: int, standing: int, episodes: int, missing: int) -> bool:
    """No wrong episode, and at most ``missing`` episodes that are unsaved or stand still."""
    return not wrong and total <= episodes and episodes - (total - standing) <= missing


def audit_episode(frames: pd.DataFrame, max_stop: int) -> tuple[tuple[int, int], int, list[str]]:
    first, last = frames.iloc[0], frames.iloc[-1]
    color, slot = combination(first)
    offset = np.asarray(last["object_position.cube"]) - np.asarray(last[f"object_position.{COLORS[color]}_platform"])
    stop = longest_stop(np.stack(frames["observation.state"]))
    problems = []
    if np.hypot(*offset[:2]) > XY_TOLERANCE or abs(offset[2] - STACKED_HEIGHT) > HEIGHT_TOLERANCE:
        problems.append(f"cube ends {np.round(offset, 3).tolist()} from its platform")
    if np.ptp(np.stack(frames["object_color.cube"]), axis=0).max() > 0:
        problems.append("the color of the cube changes")
    if stop > max_stop:
        problems.append(f"the arm stands still for {stop} frames")
    return (color, slot), stop, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--combinations", type=int, required=True, help="number of combinations the recording should hold")
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--missing", type=int, default=0, help="accept up to this many episodes that are unsaved or stand still")
    ap.add_argument("--max-stop", type=int, default=45)
    args = ap.parse_args()

    data = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{args.dataset}/data/*/*.parquet")))
    counts, stops, wrong, standing = Counter(), [], 0, 0
    for index, frames in data.groupby("episode_index"):
        combo, stop, problems = audit_episode(frames, args.max_stop)
        counts[combo] += 1
        stops.append(stop)
        if problems:
            only_standing = stop > args.max_stop and len(problems) == 1
            standing += only_standing
            wrong += not only_standing
            print(f"episode {index}: {'; '.join(problems)}")
    total = sum(counts.values())
    print(f"{args.dataset}: {total} episodes, {len(data)} frames, {wrong} wrong, {standing} with a standstill, longest stop {max(stops)} frames")
    print(f"{'cube':8s}" + "".join(f"{s:>8s}" for s in SLOTS))
    for c, name in enumerate(COLORS):
        print(f"{name:8s}" + "".join(f"{counts[c, s]:8d}" for s in range(3)))
    ok = accepted(total, wrong, standing, args.episodes, args.missing)
    ok = ok and len(counts) == args.combinations and max(counts.values()) - min(counts.values()) <= args.missing
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
