#!/usr/bin/env python3
"""Tests of extrapolation.py with synthetic traces.

  .venv/bin/python -I cp_tools/analysis/tests/test_extrapolation.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import extrapolation  # noqa: E402

# known areas: blue x 8.9..9.0, y 6.4..6.5; pink x 9.1..9.2, y 6.4..6.5
KNOWN = [((8.9, 6.4), (9.1, 6.4)), ((9.0, 6.5), (9.2, 6.5))]
# blue start, pink start, hand at the first closing, mode, status
ROLLOUTS = [
    ((8.95, 6.45), (9.15, 6.45), (8.96, 6.45), "success", "succeeded"),  # inside, 2 cm off (the cup was pushed before)
    ((8.85, 6.45), (9.15, 6.45), (8.89, 6.45), "cup pushed", "failed"),  # 5 cm outside, 1 cm beyond the edge
    ((8.97, 6.60), (9.15, 6.45), (8.97, 6.52), "cup pushed", "failed"),  # 10 cm outside, 2 cm beyond the edge
    ((8.95, 6.45), (9.15, 6.60), (8.95, 6.45), "dropped", "failed"),     # dropped 6 cm from pink, 4 cm from its area
    ((8.86, 6.45), (9.15, 6.45), None, "cup untouched", "failed"),       # never closes the gripper
    ((8.00, 6.45), (9.15, 6.45), (8.90, 6.45), "cup untouched", "aborted"),  # not counted
]


class TestExtrapolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "ds/data").mkdir(parents=True)
        frames = [{"episode_index": e, "frame_index": f, "lighting.rect_light": [5000.0, 5500.0],
                   # later frames are elsewhere: only the first one is a start
                   "object_position.blue_cup": [*(np.add(blue, f)), 0.97],
                   "object_position.pink_cup": [*(np.add(pink, f)), 0.97]}
                  for e, (blue, pink) in enumerate(KNOWN) for f in (1, 0)]
        pd.DataFrame(frames).to_parquet(self.root / "ds/data/0.parquet")
        rows = []
        for i, (blue, pink, hand, mode, status) in enumerate(ROLLOUTS):
            rows.append({"episode": i, "status": status, "mode": mode, "blue_cup_x": blue[0], "blue_cup_y": blue[1],
                         "pink_cup_x": pink[0], "pink_cup_y": pink[1], "first_close_step": 70 if hand else None})
            cup = np.tile([*blue, 0.967], (120, 1))
            cup[:5, 2] = 1.0  # falls onto the table after the reset
            if mode == "success":
                cup[60:, 0] += 0.03
            if mode == "dropped":
                cup[80:90, 2] = 1.03  # lifted: 6.3 cm above the table, but only 3 cm above its height at the reset
                cup[90:100] = [9.15, 6.54, 1.03]  # carried to where it is dropped
                cup[100:] = [9.4, 6.3, 0.94]  # and rolls away
            path = np.tile([*(hand or (8.5, 6.0)), 1.05], (120, 1))
            path[:70, :2] = 0  # the position before the closing must not matter
            np.savez(self.root / f"ep_{i:03d}.npz", hand=path, blue_cup=cup)
        pd.DataFrame(rows).to_csv(self.root / "modes.csv", index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_summary(self):
        args = ["--policy", "p", *(str(self.root / f) for f in ("modes.csv", "", "ds")), "--out", str(self.root)]
        self.assertEqual(extrapolation.main(args), 0)
        got = json.loads((self.root / "extrapolation.json").read_text())["p"]
        self.assertEqual({k: v for k, v in got.items() if isinstance(v, int)}, {
            "rollouts": 5, "gripper closed": 4, "cup outside by more than 1 cm": 2,
            "hand nearer to the known area than to the cup": 2, "dropped": 1,
            "dropped nearer to the known area than to the pink cup": 1})
        # to the cup: 2, 4, 8 and 0 cm at 0, 5, 10 and 0 cm outside
        slope, offset = np.polyfit([0, 5, 10, 0], [2, 4, 8, 0], 1)
        self.assertAlmostEqual(got["distance to the cup per cm outside"], slope, places=6)
        self.assertAlmostEqual(got["distance to the cup at the edge"], offset, places=6)
        self.assertAlmostEqual(got["r2"], np.corrcoef([0, 5, 10, 0], [2, 4, 8, 0])[0, 1] ** 2, places=6)
        self.assertAlmostEqual(got["median distance to the cup"], 6.0, places=6)
        self.assertAlmostEqual(got["median distance to the known area"], 1.5, places=6)
        self.assertTrue(np.allclose(got["distance to the pink cup when dropped"], [6.0, 6.0]))

    def test_nothing_outside(self):
        df = pd.DataFrame({"outside": [0.0, 0.0], "to_cup": [0.01, 0.02], "to_known": [0.01, 0.02],
                           "drop_to_pink": [np.nan] * 2, "drop_to_known": [np.nan] * 2})
        self.assertEqual(extrapolation.summarize(df),
                         {"rollouts": 2, "gripper closed": 2, "cup outside by more than 1 cm": 0})


if __name__ == "__main__":
    unittest.main()
