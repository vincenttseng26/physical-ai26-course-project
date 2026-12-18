"""Delete episodes from a LeRobot dataset without encoding its videos again.

`lerobot-edit-dataset --operation.type delete_episodes` (LeRobot 0.4.4) encodes every video file that held a deleted
episode a second time, with the encoder's default quality. On our recordings this made the images about 10 % less sharp,
also in the episodes that were kept. This script runs the same function of LeRobot, but copies the encoded frames of
the kept episodes. That is possible because LeRobot encodes each episode on its own, so each one starts with a keyframe.

Usage (general environment; datasets are folders under $HF_LEROBOT_HOME):
    python cp_tools/drop_episodes.py <user>/<dataset> <user>/<new_dataset> "[3, 17]"
"""
from __future__ import annotations

import argparse
import json
import logging
from fractions import Fraction
from pathlib import Path

import av
from lerobot.datasets import dataset_tools
from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset


def copy_frame_ranges(source: Path, target: Path, ranges: list[tuple[int, int]], fps: float, *_encoder) -> None:
    """Write the frames of the half-open `ranges` of one video to a new file, as they were encoded."""
    ranges = sorted(ranges)
    with av.open(str(source)) as video, av.open(str(target), "w", options={"movflags": "faststart"}) as out:
        stream = video.streams.video[0]
        copy = out.add_stream_from_template(template=stream, opaque=True)
        copy.time_base = stream.time_base
        ticks = Fraction(1, int(fps)) / stream.time_base  # per frame
        if ticks.denominator != 1:
            raise ValueError(f"{source}: time base {stream.time_base} cannot express {fps} frames per second")
        frame = written = 0
        for packet in video.demux(stream):
            if packet.dts is None:  # end of the file
                continue
            if packet.pts != packet.dts:
                raise ValueError(f"{source}: frames are not stored in display order")
            while ranges and frame >= ranges[0][1]:
                ranges.pop(0)
            if ranges and frame >= ranges[0][0]:
                if frame == ranges[0][0] and not packet.is_keyframe:
                    raise ValueError(f"{source}: frame {frame} starts an episode, but is not a keyframe")
                packet.pts = packet.dts = written * ticks.numerator
                packet.stream = copy
                out.mux(packet)
                written += 1
            frame += 1
        if ranges and frame < ranges[-1][1]:
            raise ValueError(f"{source}: has {frame} frames, but {ranges[-1][1]} are needed")


def drop_episodes(dataset: LeRobotDataset, episodes: list[int], repo_id: str, root: Path) -> LeRobotDataset:
    """LeRobot's delete_episodes with copied instead of newly encoded videos."""
    encode = dataset_tools._keep_episodes_from_video_with_av
    dataset_tools._keep_episodes_from_video_with_av = copy_frame_ranges
    try:
        return dataset_tools.delete_episodes(dataset, episodes, output_dir=root, repo_id=repo_id)
    finally:
        dataset_tools._keep_episodes_from_video_with_av = encode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id")
    ap.add_argument("new_repo_id")
    ap.add_argument("episodes", type=json.loads, help="list of the episodes to delete, e.g. '[3, 17]'")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    source, target = HF_LEROBOT_HOME / args.repo_id, HF_LEROBOT_HOME / args.new_repo_id
    if target.exists():
        raise SystemExit(f"refusing to overwrite {target}")
    new = drop_episodes(LeRobotDataset(args.repo_id, root=source), args.episodes, args.new_repo_id, target)
    print(f"{target}: {new.meta.total_episodes} episodes, {new.meta.total_frames} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
