#!/usr/bin/env python3
"""Tests of failure_modes.py (synthetic traces for every mode, then real demonstrations) and plot_grasp_error.py.

  .venv/bin/python -I cp_tools/analysis/tests/test_failure_modes.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import failure_modes as fm  # noqa: E402
import plot_grasp_error as pge  # noqa: E402

DEMOS = HERE.parents[2] / "datasets/vincenttseng26/cupstack_it1"
TABLE = 0.95
BLUE, PINK = np.array([8.85, 6.50]), np.array([9.10, 6.45])


def make(end_xy, peak, end_height, closed_at_end, hand_at_end=True, push=0.0, offset=0.0, misses=0):
    """600 steps: hand reaches the cup at 200, closes at 220, carries to end_xy at 500, then holds or opens.
    With misses, the gripper closes that many times before 220."""
    t = 600
    blue = np.tile([*BLUE, TABLE], (t, 1))
    hand = np.tile([BLUE[0] + offset, BLUE[1], TABLE + 0.5], (t, 1))
    hand[200:, 2] = TABLE + 0.08
    act = np.ones((t, 8))
    act[220:500, 7] = -1
    act[500:, 7] = -1 if closed_at_end else 1
    for i in range(misses):
        act[205 - 20 * i: 210 - 20 * i, 7] = -1
    blue[220:, 0] += push
    if peak:
        blue[300:500, 2] = TABLE + peak
        blue[500:, 2] = TABLE + end_height
        for i in range(2):
            blue[300:500, i] = np.linspace(BLUE[i], end_xy[i], 200)
            blue[500:, i] = end_xy[i]
        hand[300:, :2] = blue[300:, :2]
        hand[300:, 2] = blue[300:, 2] + 0.08
        if not hand_at_end:
            hand[500:, 2] = TABLE + 0.4
    return {"blue_cup": blue, "pink_cup": np.tile([*PINK, TABLE], (t, 1)), "hand": hand, "action": act}


class TestModes(unittest.TestCase):
    def check(self, trace, mode):
        self.assertEqual(fm.analyse(trace)["mode"], mode)

    def test_modes(self):
        self.check(make(PINK, 0, 0, False), "cup untouched")
        self.check(make(PINK, 0, 0, False, push=0.05), "cup pushed")
        self.check(make(PINK, 0.25, 0.25, True), "held at time-out")
        self.check(make(PINK + [0.03, 0], 0.25, 0.09, False, hand_at_end=False), "placed off target")
        self.check(make(PINK + [0.12, 0], 0.25, 0.0, False, hand_at_end=False), "dropped")

    def test_grasp_error(self):
        r = fm.analyse(make(PINK, 0, 0, False, offset=0.03))
        self.assertAlmostEqual(r["grasp_error_xy"], 0.03)
        self.assertEqual(r["first_close_step"], 220)

    def test_grasps(self):
        stacked = dict(end_xy=PINK, peak=0.25, end_height=0.09, closed_at_end=False, hand_at_end=False)
        self.assertEqual(fm.analyse(make(**stacked))["grasps"], 1)
        self.assertEqual(fm.analyse(make(**stacked, misses=2))["grasps"], 3)
        self.assertEqual(fm.analyse(make(**(stacked | {"closed_at_end": True})))["grasps"], 1)
        again = make(**stacked)
        again["action"][550:, 7] = -1  # closing again after the cup was lifted is not another attempt to grasp it
        self.assertEqual(fm.analyse(again)["grasps"], 1)
        again["action"][290:300, 7] = 1  # nor is closing at the very step that starts with the cup lifted
        self.assertEqual(fm.analyse(again)["grasps"], 1)
        self.assertEqual(fm.analyse(make(PINK, 0, 0, False, misses=1))["grasps"], 2)
        never = make(PINK, 0, 0, False)
        never["action"][:, 7] = 1
        self.assertEqual(fm.analyse(never)["grasps"], 0)

    def test_main_checks_log_and_traces(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rec = [{"type": "header", "seed": 42}]
            for i, (trace, ok) in enumerate([(make(PINK, 0.25, 0.09, False, hand_at_end=False, misses=1), True),
                                             (make(PINK, 0, 0, False), False),
                                             (make(PINK, 0.25, 0.09, False, hand_at_end=False), True)]):
                np.savez(d / f"ep_{i:03d}.npz", terminated=ok, truncated=not ok, **trace)
                rec.append({"type": "episode", "episode": i, "status": "succeeded" if ok else "failed",
                            "factors": {"object_position": {"blue_cup": [*BLUE, TABLE], "pink_cup": [*PINK, TABLE]},
                                        "lighting": {"rect_light": [5000, 5000]}},
                            "instruction": "pick up the blue cup and place it on the pink cup."})
            (d / "log.jsonl").write_text("\n".join(map(json.dumps, rec)))
            self.assertEqual(fm.main([str(d / "log.jsonl"), str(d), "--out", str(d)]), 0)
            res = json.loads((d / "failure_modes_run.json").read_text())
            self.assertEqual((res["modes"]["success"], res["modes"]["cup untouched"]), (2, 1))
            self.assertEqual(res["first_grasp_missed"], {"episodes": 2, "succeeded": 1})
            self.assertEqual([(r["failed"], r["attempts"]) for r in res["failures_by_dy"]], [(0, 0), (0, 0), (1, 3), (0, 0)])
            rec[1]["status"] = "failed"
            (d / "log.jsonl").write_text("\n".join(map(json.dumps, rec)))
            with self.assertRaises(SystemExit):
                fm.main([str(d / "log.jsonl"), str(d), "--out", str(d)])

    def test_grasp_error_figure(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            df = pd.DataFrame({"episode": [0, 1, 2], "status": ["succeeded", "failed", "failed"], "grasp_error_xy": [0.01, 0.06, None]})
            df.assign(nearest_demo_start=[0.005, 0.05, 0.02]).to_csv(d / "a.csv", index=False)
            df.to_csv(d / "b.csv", index=False)
            self.assertEqual(len(pge.load(d / "a.csv")), 2)  # the gripper never closed in the third episode
            self.assertEqual(pge.main([str(d / "a.csv"), "--labels", "a", "--out", str(d / "new/a.png")]), 0)
            self.assertTrue((d / "new/a.png").exists())
            found = json.loads((d / "new/a.json").read_text())
            self.assertEqual(found["rollouts"]["a"] | {"median_cm": 0}, {"median_cm": 0, "within": [1, 1], "beyond": [0, 1]})
            self.assertEqual(found["pairs"], [])
            with self.assertRaises(SystemExit):
                pge.main([str(d / "b.csv"), "--labels", "b", "--out", str(d / "b.png")])

    def test_first_grasps_are_compared_episode_by_episode(self):
        rng = np.random.default_rng(0)
        a = pd.DataFrame({"episode": range(8), "grasp_error_xy": np.linspace(0.01, 0.03, 8)} | {f: rng.uniform(5, 9, 8) for f in pge.FACTORS})
        change = np.array([-5, -4, -3, -3, -3, -2, 1, 0]) / 1000
        b = a.assign(grasp_error_xy=a["grasp_error_xy"] + change)
        r = pge.compare(a, b.iloc[::-1])  # paired by episode number, not by row
        self.assertAlmostEqual(r["median_difference_cm"], -0.3)
        self.assertEqual((r["episodes"], r["closer"], r["farther"]), (8, 6, 1))
        self.assertAlmostEqual(r["sign_test_p"], 2 * (1 + 7) / 2**7)
        self.assertTrue(-0.5 <= r["ci95_cm"][0] <= -0.3 <= r["ci95_cm"][1] <= 0.1, r)
        self.assertEqual(pge.compare(a, b.drop(index=[0, 1]))["episodes"], 6)  # a policy that never closed in two episodes
        self.assertIsNone(pge.compare(a, b.assign(pink_cup_x=b["pink_cup_x"] + 0.01)))  # other start states

    def test_demonstrations_are_grasped_and_placed(self):
        """Recorded demonstrations: lifted, ending on the pink cup; the gripper closes at the cup."""
        if not DEMOS.exists():
            self.skipTest("demonstrations not on this machine")
        cols = ["episode_index", "frame_index", "action", "object_position.blue_cup", "object_position.pink_cup"]
        df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((DEMOS / "data").rglob("*.parquet"))])
        for ep, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
            blue = np.stack(g["object_position.blue_cup"].to_numpy())
            trace = {"blue_cup": blue, "pink_cup": np.stack(g["object_position.pink_cup"].to_numpy()),
                     "action": np.stack(g["action"].to_numpy()),
                     "hand": blue + [0, 0, 0.08]}  # the hand pose is not recorded; assume it follows the cup
            r = fm.analyse(trace)
            self.assertTrue(r["lifted"], ep)
            self.assertEqual(r["mode"], "placed off target", ep)  # = resting on the pink cup; main() relabels successes
            self.assertLess(r["final_xy_to_pink"], 0.03, ep)
            self.assertIsNotNone(r["first_close_step"], ep)


if __name__ == "__main__":
    unittest.main(verbosity=2)
