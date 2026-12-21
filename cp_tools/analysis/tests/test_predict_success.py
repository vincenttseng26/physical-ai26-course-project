#!/usr/bin/env python3
"""Tests for predict_success.py: python cp_tools/analysis/tests/test_predict_success.py"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict_success as ps  # noqa: E402

POINTS = [(0.7, 95.0), (1.3, 89.0), (1.7, 50.0)]


class Predict(unittest.TestCase):
    def test_linear_between_the_two_neighbours(self):
        self.assertAlmostEqual(ps.predict(1.5, POINTS), 69.5)
        self.assertAlmostEqual(ps.predict(1.0, POINTS[::-1]), 92.0)  # order of the points does not matter

    def test_constant_beyond_the_known_distances(self):
        self.assertEqual(ps.predict(0.5, POINTS), 95.0)
        self.assertEqual(ps.predict(2.4, POINTS), 50.0)

    def test_leave_one_out(self):
        errors = ps.leave_one_out({"a": POINTS[0], "b": POINTS[1], "c": POINTS[2]})
        self.assertAlmostEqual(errors["a"], 89.0 - 95.0)  # nearest of the others
        self.assertAlmostEqual(errors["b"], 95.0 + (50.0 - 95.0) * 0.6 - 89.0)
        self.assertAlmostEqual(errors["c"], 89.0 - 50.0)


class Main(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        medians = {"a": 0.7, "b": 1.3, "c": 1.7, "d": 1.4, "new": 0.9}
        policies = {f"{key}@{step}": {"distance_cm": {"median": value + (0.0 if step == 100000 else 0.5)}}
                    for key, value in medians.items() for step in (20000, 100000)}
        (self.dir / "plans.json").write_text(json.dumps({"policies": policies}))
        for key, good in (("a", 19), ("b", 18), ("c", 10), ("d", 13)):
            rows = [{"type": "header", "version": 1}] + [
                {"type": "episode", "episode": i, "status": "succeeded" if i < good else "failed", "instruction": "", "factors": {}}
                for i in range(20)] + [{"type": "episode", "episode": 20, "status": "aborted", "instruction": "", "factors": {}}]
            (self.dir / f"{key}.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = ps.main(["--plans", str(self.dir / "plans.json"), *map(str, argv)])
        return code, out.getvalue()

    def test_prediction_with_its_range(self):
        known = [a for key in "abcd" for a in ("--known", key, self.dir / f"{key}.jsonl")]
        code, text = self.run_main(*known, "--predict", "new")
        self.assertEqual(code, 0)
        # last checkpoints only: 0.7 cm 95 %, 1.3 cm 90 %, 1.4 cm 65 %, 1.7 cm 50 % (aborted episodes do not count)
        # b from the others: 95 - 30 * 0.6 / 0.7 = 69.3; a from the others: 90 (nearest); c: 65 (nearest); d: 90 - 40 / 4 = 80
        self.assertIn("a: planned grasps 0.70 cm, success 95 %; predicted from the others 90 % (-5)", text)
        self.assertIn("b: planned grasps 1.30 cm, success 90 %; predicted from the others 69 % (-21)", text)
        self.assertIn("d: planned grasps 1.40 cm, success 65 %; predicted from the others 80 % (+15)", text)
        self.assertIn("largest error with one run left out: 20.7 points", text)
        self.assertIn("new: planned grasps 0.90 cm -> predicted 93 % (73 to 100)", text)  # 95 - 5 / 3, plus or minus 20.7
        self.assertLess(text.index("a: "), text.index("b: "))  # sorted by distance

    def test_needs_three_known_runs(self):
        with self.assertRaises(SystemExit):
            self.run_main("--known", "a", self.dir / "a.jsonl", "--known", "b", self.dir / "b.jsonl", "--predict", "new")


if __name__ == "__main__":
    unittest.main()
