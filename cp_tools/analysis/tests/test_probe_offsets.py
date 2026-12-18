#!/usr/bin/env python3
"""Tests of probe_offsets.py with made-up views, plans and recordings.

  .venv/bin/python -I cp_tools/analysis/tests/test_probe_offsets.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import probe_offsets as po  # noqa: E402
from franka import hand_position  # noqa: E402

READY = np.array([0, -0.6, 0, -2.2, 0, 1.7, 0.8])


def chunk(close: int | None, steps: int = 100) -> np.ndarray:
    """Joint 1 turns by 0.001 rad per step; the gripper closes at step `close`."""
    out = np.hstack([np.tile(READY, (steps, 1)), np.ones((steps, 1))])
    out[:, 0] += 0.001 * np.arange(steps)
    if close is not None:
        out[close:, 7] = -1
    return out


class TestPlans(unittest.TestCase):
    def test_planned_grasp(self):
        for close in (40, 0, 99):
            np.testing.assert_allclose(po.planned_grasp(chunk(close)), hand_position(READY + [0.001 * close, 0, 0, 0, 0, 0, 0])[:2])
        self.assertTrue(np.isnan(po.planned_grasp(chunk(None))).all())

    def test_compare(self):
        rng = np.random.default_rng(3)
        n = 200
        cup = rng.uniform(-0.1, 0.1, (n, 2)) + [8.9, 6.48]
        offset = rng.normal(0, 0.01, (n, 2)) + [0.004, 0]
        plans = {f"keeps {k}": cup + [0.003, 0] + k * offset + rng.normal(0, 0.0005, (n, 2)) for k in (1.0, 0.5, 0.0)}
        views = [{"driver": "keeps 1.0" if i < 80 else "other", "hand": cup[i] + offset[i], "cup": cup[i],
                  "commanded": plans["keeps 1.0"][i] + [0.001, 0] if i < 80 else cup[i] + 9} for i in range(n)]
        result = po.compare(views, plans)
        self.assertEqual(result["views"], n)
        self.assertAlmostEqual(result["offset_cm"]["median"], np.median(np.linalg.norm(offset, axis=1)) * 100)
        for k in (1.0, 0.5, 0.0):
            r = result["policies"][f"keeps {k}"]
            self.assertAlmostEqual(r["kept"], k, delta=0.02)  # the constant 3 mm of every plan do not count
            self.assertTrue(r["kept_ci"][0] < r["kept"] < r["kept_ci"][1])
        self.assertAlmostEqual(result["policies"]["keeps 1.0"]["repeats_cm"], 0.1)  # only over its own 80 rollouts
        self.assertIsNone(result["policies"]["keeps 0.0"]["repeats_cm"])
        pair = result["pairs"]["keeps 0.0 - keeps 1.0"]
        d = [np.linalg.norm(plans[p] - cup, axis=1) * 100 for p in ("keeps 1.0", "keeps 0.0")]
        self.assertAlmostEqual(pair["distance_cm"], np.median(d[1] - d[0]))
        self.assertEqual((pair["nearer"], pair["of"]), (int((d[1] < d[0]).sum()), n))
        self.assertLess(pair["p"], 1e-6)
        self.assertAlmostEqual(pair["kept"], -1, delta=0.03)
        self.assertLess(pair["kept_ci"][1], -0.9)
        self.assertIn("keeps 0.0 - keeps 1.0: distance -", po.describe(result))
        shown = {p: r["distance_cm"]["views"] for p, r in result["policies"].items()}
        np.testing.assert_allclose(shown["keeps 0.0"], d[1], atol=1e-3)

        # ten views without a grasp: they count neither for the policy nor for its pairs
        some = {p: np.where(np.arange(n)[:, None] < 10, np.nan, plan) if p == "keeps 0.0" else plan for p, plan in plans.items()}
        without = po.compare(views, some)
        r, pair = without["policies"]["keeps 0.0"], without["pairs"]["keeps 0.0 - keeps 1.0"]
        self.assertEqual((r["grasps"], without["policies"]["keeps 1.0"]["grasps"]), (n - 10, n))
        self.assertAlmostEqual(r["distance_cm"]["median"], np.median(d[1][10:]))
        self.assertEqual(r["distance_cm"]["views"][:11], [None] * 10 + [round(d[1][10], 3)])
        self.assertAlmostEqual(r["kept"], 0, delta=0.02)
        self.assertEqual((pair["nearer"], pair["of"]), (int((d[1] < d[0])[10:].sum()), n - 10))
        self.assertAlmostEqual(pair["distance_cm"], np.median((d[1] - d[0])[10:]))
        self.assertTrue(np.isfinite([*pair["distance_ci"], *pair["kept_ci"]]).all())
        json.loads(json.dumps(without, allow_nan=False))
        shown["keeps 0.0"] = r["distance_cm"]["views"]
        with tempfile.TemporaryDirectory() as tmp:
            po.plot(shown, Path(tmp) / "new/fig.png")
            self.assertGreater((Path(tmp) / "new/fig.png").stat().st_size, 10_000)

    def test_sign_test(self):
        self.assertEqual(po.sign_test(np.array([-1.0, -2, -3, 0, 4])), (3, 4, 10 / 16))
        self.assertEqual(po.sign_test(np.array([-1.0, 1.0])), (1, 2, 1.0))


class TestRecordings(unittest.TestCase):
    """Episode 0 closes the gripper at step 245, episode 1 at step 100, episode 2 never, episode 3 was aborted."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        records = [{"type": "header", "seed": 42}]
        for e, (close, status) in enumerate(((245, "succeeded"), (100, "failed"), (None, "failed"), (50, "aborted"))):
            records.append({"type": "episode", "episode": e, "status": status, "instruction": "x", "factors": {}})
            t = np.arange(300)[:, None]
            np.savez(self.folder / f"ep_{e:03d}.npz", action=chunk(close, 300), joint_pos=np.tile(t, 9) / 1000,
                     hand=np.tile(t, 3) / 100, blue_cup=np.tile(t, 3) / 200)
            frames = np.empty((150, 48, 128, 3), np.uint8)  # frame k: gray level k in front, 255 - k at the wrist
            frames[:, :, :64] = np.arange(150)[:, None, None, None]
            frames[:, :, 64:] = 255 - np.arange(150)[:, None, None, None]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "128x48", "-r", "30",
                            "-i", "-", "-c:v", "libx264", "-crf", "5", "-pix_fmt", "yuv420p", str(self.folder / f"ep_{e:03d}.mp4")],
                           input=frames.tobytes(), check=True)
        (self.folder / "rollout.jsonl").write_text("\n".join(json.dumps(r) for r in records))

    def tearDown(self):
        self.tmp.cleanup()

    def test_views_and_images(self):
        views = po.load_views("a", self.folder)
        self.assertEqual([(v["episode"], v["step"], v["driver"]) for v in views], [(0, 200, "a"), (1, 100, "a")])
        np.testing.assert_allclose(views[0]["state"], [0.2] * 9, rtol=1e-6)
        np.testing.assert_allclose(views[0]["hand"], [2.0, 2.0])
        np.testing.assert_allclose(views[0]["cup"], [1.0, 1.0])
        for view, close in zip(views, (245, 100)):  # the grasp that was commanded in the episode, not only in the chunk
            np.testing.assert_allclose(view["commanded"], hand_position(READY + [0.001 * close, 0, 0, 0, 0, 0, 0])[:2])
        images = po.ViewImages(views).images
        for i, frame in ((0, 100), (1, 50)):
            front, wrist = (x.float() for x in images[i])
            self.assertEqual(tuple(front.shape), (3, 48, 64))
            self.assertLess(abs(float(front.mean()) - frame), 2)
            self.assertLess(abs(float(wrist.mean()) - (255 - frame)), 2)


if __name__ == "__main__":
    unittest.main()
