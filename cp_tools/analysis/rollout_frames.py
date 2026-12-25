#!/usr/bin/env python3
"""Cut still images of one rollout episode out of the recording written by cp_tools/rollout_record.py.

By default the four moments are found from the trace of the episode. Cup Stacking:
  reach      hand first above the blue cup (within 3 cm horizontally), gripper still open
  grasp      blue cup first 1 cm off the table
  transport  lifted cup first at half of its starting distance to the pink cup
  place      last recorded frame
Cube Sorting:
  start      first recorded frame
  lifted     cube first 3 cm above the table
  released   the gripper first opens above a platform, the moment that decides in cube_sorting.py
  end        last recorded frame
A moment that never happens (failed episode) is reported and skipped. --steps picks control steps by hand; it is needed for
other tasks.

Usage:
  python -I rollout_frames.py outputs/rollout_record/act_it1 12 --out out/ [--camera front|wrist|both]
                              [--steps 0 300 600 1199]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves this folder out

FRAME_STRIDE = 2  # rollout_record.py writes one video frame every 2 control steps, starting at step 0
REACH_XY = 0.03
OFF_TABLE = 0.01
LIFT = 0.05
SETTLED = 60  # steps within which the cup has come to rest on the table


def first(mask: np.ndarray) -> int | None:
    return int(np.argmax(mask)) if mask.any() else None


def moments(trace) -> dict[str, int | None]:
    """Control step of each named moment, or None if it does not happen."""
    if "cube" in trace:
        from cube_sorting import LIFT as CUBE_LIFT, cube_height, ending

        return {
            "start": 0,
            "lifted": first(cube_height(trace) >= CUBE_LIFT),
            "released": ending(trace, 0)["release_step"],  # does not depend on the color
            "end": len(trace["cube"]) - 1,
        }
    blue, pink, hand = (np.asarray(trace[k], dtype=float) for k in ("blue_cup", "pink_cup", "hand"))
    is_open = np.asarray(trace["action"])[:, 7] >= 0
    height = blue[:, 2] - blue[:SETTLED, 2].min()
    height[: first(height < OFF_TABLE)] = 0  # after the reset the cup falls the last centimetres onto the table
    to_pink = np.linalg.norm(blue[:, :2] - pink[:, :2], axis=1)
    above = np.linalg.norm(hand[:, :2] - blue[:, :2], axis=1) <= REACH_XY
    return {
        "reach": first(above & is_open),
        "grasp": first(height >= OFF_TABLE),
        "transport": first((height >= LIFT) & (to_pink <= to_pink[0] / 2)),
        "place": len(blue) - 1,
    }


def grab(video: Path, frame: int, size: tuple[int, int]) -> np.ndarray:
    """One RGB frame, by index, as (height, width, 3)."""
    width, height = size
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, stdout=subprocess.PIPE).stdout
    if len(raw) != width * height * 3:
        raise ValueError(f"{video} has no frame {frame}")
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def video_info(video: Path) -> tuple[tuple[int, int], int]:
    """((width, height), number of frames)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_read_packets", "-of", "csv=p=0", str(video)],
        check=True, stdout=subprocess.PIPE, text=True).stdout
    width, height, frames = (int(v) for v in out.strip().strip(",").split(","))
    return (width, height), frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", type=Path)
    ap.add_argument("episode", type=int)
    ap.add_argument("--out", type=Path, default=Path("analysis_out"))
    ap.add_argument("--camera", choices=("front", "wrist", "both"), default="front")
    ap.add_argument("--steps", type=int, nargs="+", help="control steps to cut instead of the named moments")
    args = ap.parse_args(argv)

    stem = f"ep_{args.episode:03d}"
    video = args.traces / f"{stem}.mp4"
    with np.load(args.traces / f"{stem}.npz") as data:
        trace = {k: data[k] for k in data.files}
    if not args.steps and "blue_cup" not in trace and "cube" not in trace:
        ap.error("the named moments are those of Cup Stacking and Cube Sorting; give --steps")
    wanted = {f"step{s:04d}": s for s in args.steps} if args.steps else moments(trace)
    size, frames = video_info(video)
    args.out.mkdir(parents=True, exist_ok=True)
    n_steps = len(trace["hand"])
    outcome = "success" if trace["terminated"] else "time-out" if trace["truncated"] else "aborted"
    print(f"{stem}: {n_steps} steps, {frames} frames, {outcome}")
    for name, step in wanted.items():
        if step is None:
            print(f"  {name:10s} never happens")
            continue
        if not 0 <= step < n_steps:
            sys.exit(f"step {step} is outside the episode (0..{n_steps - 1})")
        # Row `step` is the state after `step` steps; an odd step has no frame of its own and takes the next one.
        frame = min((step + FRAME_STRIDE - 1) // FRAME_STRIDE, frames - 1)
        image = grab(video, frame, size)
        half = image.shape[1] // 2  # front | wrist
        image = {"front": image[:, :half], "wrist": image[:, half:], "both": image}[args.camera]
        path = args.out / f"{stem}_{name}.png"
        Image.fromarray(image).save(path)
        print(f"  {name:10s} step {step:4d} ({step / 60:5.2f} s) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
