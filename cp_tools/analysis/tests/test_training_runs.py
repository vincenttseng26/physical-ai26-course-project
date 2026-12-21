#!/usr/bin/env python3
"""Tests for plot_training_runs.py: python cp_tools/analysis/tests/test_training_runs.py"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_training_runs as runs  # noqa: E402


class Spread(unittest.TestCase):
    def test_labels_that_do_not_touch_stay_where_they_are(self):
        self.assertEqual(runs.spread([0.5, 2.0, 1.2], 0.2), [0.5, 2.0, 1.2])

    def test_close_labels_are_moved_apart_around_their_centre(self):
        a, b, c = runs.spread([1.0, 1.1, 3.0], 0.5)
        self.assertAlmostEqual(b - a, 0.5)
        self.assertAlmostEqual((a + b) / 2, 1.05)
        self.assertEqual(c, 3.0)

    def test_a_moved_group_pushes_the_next_label(self):
        out = runs.spread([1.0, 1.0, 1.3], 0.4)
        self.assertTrue(all(b - a > 0.399 for a, b in zip(out, out[1:])))


class Figure(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        policies = {f"{run}@{step}": {"distance_cm": {"median": value}} for run, step, value in
                    (("it3", 40000, 1.4), ("it3", 20000, 1.3), ("it3_s1001", 20000, 1.0), ("it3_s1001", 40000, 1.7),
                     ("it3_s1002", 20000, 1.1), ("it3_s1002", 40000, 1.2), ("other", 20000, 9.0))}
        (self.dir / "plans.json").write_text(json.dumps({"policies": policies}))
        for name, losses in (("a.log", (2.0, 0.2, 0.1)), ("b.log", (2.0, 0.1, 0.05))):
            (self.dir / name).write_text("'log_freq': 200\n" + "".join(
                f"INFO ot_train.py:435 step:{200 * (i + 1)} smpl:1K loss:{v} lr:1.0e-05\n" for i, v in enumerate(losses)))
        for name, good in (("a.jsonl", 9), ("b.jsonl", 5)):
            rows = [{"type": "header", "version": 1}] + [
                {"type": "episode", "episode": i, "status": "succeeded" if i < good else "failed", "instruction": "pick up the blue cup", "factors": {}}
                for i in range(10)] + [{"type": "episode", "episode": 10, "status": "aborted", "instruction": "", "factors": {}}]
            (self.dir / name).write_text("\n".join(map(json.dumps, rows)))

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = runs.main(["--plans", str(self.dir / "plans.json"), "--out", str(self.dir / "out.png"), *map(str, argv)])
        return code, out.getvalue()

    def test_checkpoints_are_sorted_and_belong_to_the_run(self):
        plans = json.loads((self.dir / "plans.json").read_text())
        self.assertEqual(runs.checkpoints(plans, "it3"), ([20000, 40000], [1.3, 1.4]))
        self.assertEqual(runs.checkpoints(plans, "it3_s1001"), ([20000, 40000], [1.0, 1.7]))
        with self.assertRaises(SystemExit):
            runs.checkpoints(plans, "it")  # a part of a name is not the run

    def test_figure_and_numbers(self):
        d = self.dir
        code, text = self.run_main("--run", "Iteration 3", "it3", d / "a.log", d / "a.jsonl",
                                   "--again", "Iteration 3", "it3_s1001", d / "b.log", d / "b.jsonl")
        self.assertEqual(code, 0)
        self.assertTrue((d / "out.png").stat().st_size > 5000)
        first, second = json.loads((d / "out.json").read_text())
        self.assertEqual((first["success_rate"], second["success_rate"]), (0.9, 0.5))  # aborted episodes do not count
        self.assertEqual((first["again"], second["again"]), (False, True))
        self.assertEqual((first["training"], second["training"]), (1, 2))
        self.assertEqual(second["median_cm"], [1.0, 1.7])
        self.assertAlmostEqual(second["mean_loss_last_10pct"], 0.05)
        self.assertIn("Iteration 3 (second training)", text)

    def test_parts_can_be_missing(self):
        code, text = self.run_main("--run", "Iteration 1", "-", self.dir / "a.log", "-", "--run", "Iteration 3", "it3", "-", "-")
        self.assertEqual(code, 0)
        self.assertEqual(text.count("no rollout"), 2)

    def test_further_trainings_are_counted_per_label(self):
        d = self.dir
        code, text = self.run_main("--run", "Iteration 3", "it3", d / "a.log", d / "a.jsonl", "--run", "Iteration 2", "other", "-", "-",
                                   "--again", "Iteration 3", "it3_s1001", d / "b.log", d / "b.jsonl",
                                   "--again", "Iteration 2", "it3_s1001", "-", "-",
                                   "--again", "Iteration 3", "it3_s1002", "-", d / "a.jsonl")
        self.assertEqual(code, 0)
        summary = json.loads((d / "out.json").read_text())
        self.assertEqual([(e["label"], e["training"]) for e in summary],
                         [("Iteration 3", 1), ("Iteration 2", 1), ("Iteration 3", 2), ("Iteration 2", 2), ("Iteration 3", 3)])
        self.assertEqual(summary[-1]["median_cm"], [1.1, 1.2])
        self.assertIn("Iteration 3 (third training)", text)
        self.assertIn("Iteration 2 (second training)", text)

    def test_at_most_three_trainings_per_label(self):
        with self.assertRaises(SystemExit):
            self.run_main("--run", "Iteration 3", "it3", "-", "-", *["--again", "Iteration 3", "it3_s1001", "-", "-"] * 3)

    def test_a_second_training_needs_a_first_one(self):
        with self.assertRaises(SystemExit):
            self.run_main("--run", "Iteration 3", "it3", "-", "-", "--again", "Iteration 4", "it3_s1001", "-", "-")


if __name__ == "__main__":
    unittest.main()
