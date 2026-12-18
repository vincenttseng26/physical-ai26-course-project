#!/usr/bin/env python3
"""Tests of range_test.py and relative_position.py with synthetic data.

  .venv/bin/python -I cp_tools/analysis/tests/test_range.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import range_test  # noqa: E402
import relative_position  # noqa: E402

# offset of blue x, blue y, pink x, pink y from the nominal positions (m), outcome
EPISODES = [
    ((0.00, 0.10, -0.05, 0.02), "succeeded"),   # inside the public range
    ((0.109, 0.00, 0.00, -0.109), "succeeded"),  # inside the training range only
    ((-0.12, 0.00, 0.00, 0.00), "failed"),      # blue 1 cm outside
    ((0.00, 0.00, 0.00, 0.145), "succeeded"),   # pink 3.5 cm outside
    ((0.15, 0.00, 0.115, 0.00), "failed"),      # both outside, 4 cm at most
    ((0.15, 0.00, 0.00, 0.00), "aborted"),      # not counted
]


class TestRange(unittest.TestCase):
    def test_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            log, out = Path(tmp) / "log.jsonl", Path(tmp) / "new/out"
            lines = [{"type": "header"}]
            for i, ((bx, by, px, py), status) in enumerate(EPISODES):
                lines.append({"type": "episode", "episode": i, "status": status,
                              "instruction": "pick up the blue cup and place it on the pink cup.",
                              "factors": {"object_position": {"blue_cup": [8.90 + bx, 6.48 + by, 1.0],
                                                              "pink_cup": [9.10 + px, 6.48 + py, 1.0]},
                                          "lighting": {"rect_light": [5000.0, 5000.0]}}})
            log.write_text("\n".join(map(json.dumps, lines)))
            self.assertEqual(range_test.main([str(log), "--labels", "run", "--out", str(out)]), 0)
            got = json.loads((out / "range_test.json").read_text())["run"]
            self.assertTrue((out / "range_test.png").stat().st_size > 10_000)
        counts = {k: (v["successes"], v["n"]) for k, v in got.items() if k != "log"}
        self.assertEqual(counts, {
            "all episodes": (3, 5), "both cups inside": (2, 2), "only blue cup outside": (0, 1),
            "only pink cup outside": (1, 1), "both cups outside": (0, 1),
            "up to 2 cm outside": (0, 1), "more than 2 cm outside": (1, 2)})


class TestRelativePosition(unittest.TestCase):
    def test_both_kinds_of_csv(self):
        xy = "blue_cup_x,blue_cup_y,pink_cup_x,pink_cup_y"
        with tempfile.TemporaryDirectory() as tmp:
            rec, ev, out = Path(tmp) / "attempts.csv", Path(tmp) / "episodes.csv", Path(tmp) / "new/fig.png"
            rec.write_text(f"{xy},saved\n8.9,6.5,9.1,6.35,False\n8.9,6.5,9.1,6.6,True\n")
            ev.write_text(f"{xy},status\n8.9,6.5,9.1,6.35,failed\n8.9,6.5,9.1,6.38,succeeded\n8.9,6.5,9.1,6.5,aborted\n")
            self.assertEqual(relative_position.main(["--panel", "a", str(rec), "--panel", "b", str(ev), "--out", str(out)]), 0)
            got = json.loads(out.with_suffix(".json").read_text())
            self.assertTrue(out.stat().st_size > 10_000)
            with self.assertRaises(SystemExit):
                rec.write_text(f"{xy}\n8.9,6.5,9.1,6.35\n")
                relative_position.load(rec)
        self.assertEqual([(r["failed"], r["attempts"]) for r in got["a"]], [(1, 1), (0, 0), (0, 0), (0, 1)])
        self.assertEqual([(r["failed"], r["attempts"]) for r in got["b"]], [(1, 2), (0, 0), (0, 0), (0, 0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
