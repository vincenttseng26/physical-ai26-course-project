#!/usr/bin/env python3
"""Run both analysis scripts on the synthetic inputs and check the results.

  .venv/bin/python -I cp_tools/analysis/tests/test_analysis.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # -I drops the script directory from sys.path
sys.path.insert(0, str(HERE))

import make_synthetic  # noqa: E402
import plot_train_loss  # noqa: E402
import summarize_rollout  # noqa: E402

DATA = HERE / "data"
SPECS = HERE.parents[2] / "my_specs/cup_stacking"


class TestAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_synthetic.main()
        cls.tmp = HERE / "out"  # inspect the figures here

    def test_wilson(self):
        lo, hi = summarize_rollout.wilson(7, 10)
        self.assertAlmostEqual(lo, 0.3968, places=3)
        self.assertAlmostEqual(hi, 0.8922, places=3)
        lo, hi = summarize_rollout.wilson(0, 20)
        self.assertAlmostEqual(lo, 0.0, places=9)
        self.assertAlmostEqual(hi, 0.1611, places=3)

    def test_form(self):
        f = summarize_rollout.instruction_form
        self.assertEqual(f("pick up the blue object and place it on the pink object."), "color")
        self.assertEqual(f("pick up the blue cup and place it on the pink cup."), "name")
        self.assertEqual(f("pick up the blue cup and place it on the pink object."), "mixed")
        self.assertEqual(f(None), "unknown")

    def test_spec_parse(self):
        areas = summarize_rollout.parse_pose_spec(SPECS / "object_pose.ttl")
        self.assertEqual(areas["blue_cup"], (8.80, 9.00, 6.38, 6.58))
        self.assertEqual(areas["pink_cup"], (9.00, 9.20, 6.38, 6.58))
        self.assertEqual(summarize_rollout.parse_light_spec(SPECS / "image_augmentation.ttl"),
                         (2500.0, 8000.0, 3000.0, 6500.0))

    def test_summarize(self):
        out = self.tmp / "rollout"
        rc = summarize_rollout.main([str(DATA / "rollout_iter1.jsonl"), str(DATA / "rollout_iter2.jsonl"),
                                     "--labels", "iter1", "iter2", "--out", str(out),
                                     "--pose-spec", str(SPECS / "object_pose.ttl"),
                                     "--light-spec", str(SPECS / "image_augmentation.ttl")])
        self.assertEqual(rc, 0)
        res = json.loads((out / "summary.json").read_text())
        self.assertEqual([r["label"] for r in res], ["iter1", "iter2"])
        for r in res:
            c = r["status_counts"]
            self.assertEqual(c["aborted"], 2)
            self.assertEqual(c["succeeded"] + c["failed"], 48)
            self.assertEqual(r["overall"]["n"], 48)
            self.assertEqual(sum(v["n"] for v in r["by_instruction_form"].values()), 48)
            self.assertEqual(r["spec_region"]["inside"]["n"] + r["spec_region"]["outside"]["n"], 48)
            for fig in r["figures"]:
                self.assertTrue(Path(fig).stat().st_size > 10_000)
        self.assertGreater(res[0]["spec_region"]["outside"]["n"], 0)   # spread 0.12 > spec half-width
        self.assertEqual(res[1]["spec_region"]["outside"]["n"], 0)     # spread 0.10 = spec half-width
        self.assertTrue((out / "summary.csv").exists())

    def test_format_big_number_matches_lerobot(self):
        try:
            from lerobot.utils.utils import format_big_number as ref
        except Exception:  # lerobot not importable in this interpreter
            self.skipTest("lerobot not installed")
        for n in (0, 200, 999, 1000, 1400, 1500, 2500, 99_800, 999_499, 999_500, 1_234_567):
            self.assertEqual(plot_train_loss.format_big_number(n), ref(n))

    def test_train_loss(self):
        df, freq = plot_train_loss.parse_log(DATA / "train_run1.log")
        self.assertEqual(freq, 200)
        self.assertEqual(len(df), 100)
        self.assertEqual(list(df["step"]), list(range(200, 20001, 200)))   # exact despite "1K", "2K", ...
        df2, freq2 = plot_train_loss.parse_log(DATA / "train_run2.log")
        self.assertEqual(freq2, 500)
        self.assertEqual(list(df2["step"]), list(range(500, 30001, 500)))
        self.assertAlmostEqual(df.loc[0, "lr"], 1e-4)
        out = self.tmp / "new_folder/loss.png"  # the folder does not exist yet
        rc = plot_train_loss.main([str(DATA / "train_run1.log"), str(DATA / "train_run2.log"),
                                   "--labels", "iter 1", "iter 2", "--out", str(out), "--smooth", "5"])
        self.assertEqual(rc, 0)
        self.assertTrue(out.stat().st_size > 10_000)
        summary = json.loads(out.with_suffix(".json").read_text())
        self.assertEqual(summary[0]["last_step"], 20000)
        self.assertLess(summary[0]["final_loss"], summary[0]["first_loss"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
