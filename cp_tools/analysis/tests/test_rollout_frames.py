#!/usr/bin/env python3
"""Tests of rollout_frames.py: the named moments on a synthetic trace, and the frame that is cut.

  .venv/bin/python -I cp_tools/analysis/tests/test_rollout_frames.py
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rollout_frames as rf  # noqa: E402

TABLE = 0.95
WIDTH, HEIGHT = 64, 48  # one camera


def make(lift: bool = True) -> dict[str, np.ndarray]:
    """200 steps: above the cup at 50, closes at 60, lifts from 80, over the pink cup (0.2 m away) at 180.

    As in the simulator, the cup starts 3 cm above the table and falls onto it within the first steps.
    """
    t = 200
    blue = np.tile([8.9, 6.5, TABLE], (t, 1))
    blue[:5, 2] = TABLE + np.linspace(0.033, 0.011, 5)
    hand = np.tile([8.7, 6.5, TABLE + 0.4], (t, 1))
    hand[50:, 0] = 8.9
    act = np.ones((t, 8))
    act[60:, 7] = -1
    if lift:
        blue[80:100, 2] = TABLE + np.linspace(0.002, 0.2, 20)
        blue[100:, 2] = TABLE + 0.2
        blue[100:180, 0] = np.linspace(8.9, 9.1, 80)
        blue[180:, 0] = 9.1
        hand[80:, :2] = blue[80:, :2]
    return {"blue_cup": blue, "pink_cup": np.tile([9.1, 6.5, TABLE], (t, 1)), "hand": hand, "action": act,
            "terminated": np.array(lift), "truncated": np.array(not lift)}


def write_video(path: Path, frames: int) -> None:
    """Frame k is gray level 2k on the front half and 200 on the wrist half."""
    data = np.empty((frames, HEIGHT, 2 * WIDTH, 3), np.uint8)
    data[:, :, :WIDTH] = (2 * np.arange(frames))[:, None, None, None]
    data[:, :, WIDTH:] = 200
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * WIDTH}x{HEIGHT}",
                    "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "5", "-pix_fmt", "yuv420p", str(path)],
                   input=data.tobytes(), check=True)


class TestRolloutFrames(unittest.TestCase):
    def test_moments(self):
        m = rf.moments(make())
        self.assertEqual(m["reach"], 50)
        self.assertEqual(m["place"], 199)
        self.assertTrue(80 < m["grasp"] < 100)
        self.assertTrue(138 <= m["transport"] <= 142)

    def test_missing_moments(self):
        m = rf.moments(make(lift=False))
        self.assertEqual((m["reach"], m["grasp"], m["transport"], m["place"]), (50, None, None, 199))

    def test_cube_sorting(self):
        def cube(*path):
            position = np.zeros((200, 3))
            is_open = np.ones(200, bool)
            for (start, x, height, opened), end in zip(path, [*(p[0] for p in path[1:]), 200]):
                position[start:end], is_open[start:end] = (x, 6.6, TABLE + height), opened
            fingers = np.where(is_open, 0.04, 0.02)[:, None].repeat(9, axis=1)
            platforms = {f"{c}_platform": np.tile([x, 6.6, 0.88], (200, 1)) for c, x in (("red", 8.83), ("green", 9.0), ("blue", 9.17))}
            return {"cube": position, "hand": position, "joint_pos": fingers, "action": np.where(is_open, 1.0, -1.0)[:, None].repeat(8, axis=1)} | platforms

        carried = (0, 9.1, 0, True), (50, 9.1, 0, False), (60, 9.1, 0.12, False)
        self.assertEqual(rf.moments(cube(*carried, (120, 8.83, 0.01, False), (130, 8.83, 0.01, True))), {"start": 0, "lifted": 60, "released": 130, "end": 199})
        self.assertEqual(rf.moments(cube(*carried)), {"start": 0, "lifted": 60, "released": None, "end": 199})
        self.assertEqual(rf.moments(cube((0, 9.1, 0, True))), {"start": 0, "lifted": None, "released": None, "end": 199})
        with tempfile.TemporaryDirectory() as tmp:  # as a command: python -I does not search the folder of the script
            np.savez(Path(tmp) / "ep_000.npz", terminated=False, truncated=True, **cube(*carried))
            write_video(Path(tmp) / "ep_000.mp4", 100)
            subprocess.run([sys.executable, "-I", rf.__file__, tmp, "0", "--out", tmp], check=True, stdout=subprocess.DEVNULL)
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("*.png")), [f"ep_000_{m}.png" for m in ("end", "lifted", "start")])

    def run_main(self, folder: Path, *extra: str, frames: int = 100, **flags) -> str:
        np.savez_compressed(folder / "ep_003.npz", **(make() | flags))
        write_video(folder / "ep_003.mp4", frames)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rf.main([str(folder), "3", "--out", str(folder / "out"), *extra])
        return out.getvalue()

    def test_cut_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = self.run_main(folder, "--steps", "0", "81", "100", "199")
            self.assertIn("200 steps, 100 frames, success", out)
            for step, frame in ((0, 0), (81, 41), (100, 50), (199, 99)):  # an odd step takes the next frame
                image = np.asarray(Image.open(folder / f"out/ep_003_step{step:04d}.png")).astype(int)
                self.assertEqual(image.shape, (HEIGHT, WIDTH, 3))
                self.assertLessEqual(abs(image.mean() - 2 * frame), 2)

    def test_aborted_episode(self):
        # Aborted after 200 steps: the frame after the last step exists (101 frames) and is the "place" still.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = self.run_main(folder, frames=101, terminated=np.array(False), truncated=np.array(False))
            self.assertIn("101 frames, aborted", out)
            self.assertLessEqual(abs(np.asarray(Image.open(folder / "out/ep_003_place.png")).mean() - 200), 2)

    def test_cameras(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.run_main(folder, "--camera", "wrist")
            self.assertLessEqual(abs(np.asarray(Image.open(folder / "out/ep_003_place.png")).mean() - 200), 2)
            names = sorted(p.name for p in (folder / "out").iterdir())
            self.assertEqual(names, [f"ep_003_{m}.png" for m in ("grasp", "place", "reach", "transport")])

    def test_step_outside(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            self.run_main(Path(tmp), "--steps", "200")


if __name__ == "__main__":
    unittest.main()
