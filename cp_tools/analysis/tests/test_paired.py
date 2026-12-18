#!/usr/bin/env python3
"""Tests of paired_compare.py.

  .venv/bin/python -I cp_tools/analysis/tests/test_paired.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import make_synthetic  # noqa: E402
import paired_compare as pc  # noqa: E402
from summarize_rollout import load_log  # noqa: E402

DATA = HERE / "data"
REPO = HERE.parents[2]
SPECS = [REPO / "my_specs/cup_stacking" / f for f in ("object_pose.ttl", "image_augmentation.ttl")]
IT1 = REPO / "datasets/vincenttseng26/cupstack_it1"


def write_variant(src: Path, dst: Path, flip=(), edit=None, header=None) -> Path:
    """Copy a log, flipping the outcome of some episodes and optionally editing records."""
    lines = []
    for line in src.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec["type"] == "header":
            rec.update(header or {})
        else:
            if rec["episode"] in flip:
                rec["status"] = "failed" if rec["status"] == "succeeded" else "succeeded"
            if edit:
                edit(rec)
        lines.append(json.dumps(rec))
    dst.write_text("\n".join(lines) + "\n")
    return dst


class TestPaired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_synthetic.main()
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.a = write_variant(DATA / "rollout_iter1.jsonl", cls.tmp / "a.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_mcnemar(self):
        self.assertAlmostEqual(pc.mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertAlmostEqual(pc.mcnemar_exact(9, 1), 2 * 11 / 1024)
        self.assertEqual(pc.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(pc.mcnemar_exact(4, 4), 1.0)

    def test_interval_published_example(self):
        """Newcombe (1998), p. 2641, as quoted in the NCSS PASS documentation: 20, 12, 2, 16 of 50 pairs."""
        d, lo, hi = pc.paired_difference_ci(both=20, only_a=2, only_b=12, neither=16)
        self.assertAlmostEqual(d, 0.20)
        self.assertAlmostEqual(lo, 0.0562, places=4)
        self.assertAlmostEqual(hi, 0.3292, places=4)

    def test_interval_direction_and_bounds(self):
        d, lo, hi = pc.paired_difference_ci(both=20, only_a=2, only_b=40, neither=38)
        self.assertAlmostEqual(d, 0.38)
        self.assertTrue(0 < lo < d < hi < 1)
        d2, lo2, hi2 = pc.paired_difference_ci(both=20, only_a=40, only_b=2, neither=38)
        self.assertAlmostEqual(d2, -d)
        self.assertAlmostEqual(lo2, -hi)
        self.assertAlmostEqual(hi2, -lo)
        for args in ((100, 0, 0, 0), (0, 0, 0, 100), (0, 0, 100, 0), (50, 0, 0, 50)):
            d, lo, hi = pc.paired_difference_ci(*args)
            self.assertTrue(-1 <= lo <= d <= hi <= 1, args)

    def test_interval_coverage(self):
        """The 95% interval contains the true difference about 95% of the time (n = 100 pairs)."""
        rng = np.random.default_rng(0)
        for probs in ((0.10, 0.05, 0.45, 0.40), (0.60, 0.05, 0.25, 0.10), (0.02, 0.03, 0.15, 0.80),
                      (0.25, 0.25, 0.25, 0.25)):
            truth = probs[2] - probs[1]
            hits = 0
            draws = rng.multinomial(100, probs, size=4000)
            for both, only_a, only_b, neither in draws:
                _, lo, hi = pc.paired_difference_ci(int(both), int(only_a), int(only_b), int(neither))
                hits += lo <= truth <= hi
            self.assertGreater(hits / len(draws), 0.935, probs)

    def test_pairing_counts(self):
        _, df = load_log(self.a)
        failed = df[df.status == "failed"].episode.tolist()
        won = df[df.status == "succeeded"].episode.tolist()
        b = write_variant(self.a, self.tmp / "b.jsonl", flip=set(failed[:6] + won[:1]))
        m = pc.pair_logs(self.a, b)
        s = pc.paired_summary(m.ok_a, m.ok_b)
        self.assertEqual((s["n_pairs"], s["only_a"], s["only_b"]), (48, 1, 6))
        self.assertEqual(s["b"]["successes"] - s["a"]["successes"], 5)
        self.assertAlmostEqual(s["mcnemar_exact_p"], 2 * 8 / 128)

    def test_unpaired_logs_are_rejected(self):
        def shift(rec):
            if rec["episode"] == 3:
                rec["factors"]["object_position"]["blue_cup"][0] += 0.01
        moved = write_variant(self.a, self.tmp / "moved.jsonl", edit=shift)
        with self.assertRaises(SystemExit):
            pc.pair_logs(self.a, moved)
        with self.assertRaises(SystemExit):
            pc.pair_logs(self.a, write_variant(self.a, self.tmp / "seed.jsonl", header={"seed": 7}))

        def reword(rec):
            if rec["episode"] == 3:
                rec["instruction"] = "something else"
        with self.assertRaises(SystemExit):
            pc.pair_logs(self.a, write_variant(self.a, self.tmp / "text.jsonl", edit=reword))

    def test_malformed_logs_are_rejected(self):
        def no_light(rec):
            if rec["episode"] == 3:
                rec["factors"]["lighting"] = {}
        bad = write_variant(self.a, self.tmp / "nolight.jsonl", edit=no_light)
        with self.assertRaises(SystemExit):
            pc.pair_logs(bad, bad)

        def odd_status(rec):
            if rec["episode"] == 3:
                rec["status"] = "success"
        with self.assertRaises(SystemExit):
            pc.pair_logs(self.a, write_variant(self.a, self.tmp / "status.jsonl", edit=odd_status))

    def test_cell_edges(self):
        """An interior edge belongs to the upper cell, the outer edge to the last cell."""
        import pandas as pd
        grid = pc.spec_grids(SPECS[:1])["blue_cup"]
        df = pd.DataFrame({"blue_cup_x": [8.80, 8.85, 8.95, 9.00, 9.000002, 8.79],
                           "blue_cup_y": [6.38, 6.43, 6.53, 6.58, 6.40, 6.40]})
        self.assertEqual(pc.cells(df, grid), [(0, 0), (1, 1), (3, 3), (3, 3), None, None])

    def test_coverage_split_matches_course_tool(self):
        """Counts printed by `store.py compare` for this log and the iteration-1 store."""
        if not IT1.exists():
            self.skipTest("iteration-1 dataset not on this machine")
        _, df = load_log(self.a)
        df = df[df.status.isin(pc.COUNTED)]
        ok = df.status == "succeeded"
        cov = pc.covered(df, pc.dataset_starts(IT1), pc.spec_grids(SPECS))
        got = {k: (int((ok & v).sum()), int(v.sum())) for k, v in cov.items()}
        self.assertEqual(got["blue_cup"], (11, 14))
        self.assertEqual(got["pink_cup"], (5, 7))
        self.assertEqual(got["both cups"], (3, 4))
        self.assertEqual(got["lighting"], (5, 8))

    def test_main(self):
        b = write_variant(self.a, self.tmp / "b2.jsonl", flip={0, 1})
        rc = pc.main([str(self.a), str(b), "--labels", "it1", "it2", "--out", str(self.tmp)])
        self.assertEqual(rc, 0)
        res = json.loads((self.tmp / "paired_it1_it2.json").read_text())
        self.assertEqual(res["overall"]["n_pairs"], 48)
        m = pc.pair_logs(self.a, b)
        near = res["splits"]["pink cup > 5 cm nearer"]["n_pairs"]
        self.assertEqual(near, sum(blue - pink > 0.05 for blue, pink in zip(m.blue_cup_y, m.pink_cup_y)))
        self.assertTrue(0 < near < 48)
        self.assertEqual(near + res["splits"]["other positions"]["n_pairs"], 48)
        self.assertNotIn("blue_cup_lifted", res)

    def test_lifted_cups(self):
        m = pc.pair_logs(self.a, self.a)
        events = m[["episode", *pc.FACTORS]]
        up_a, up_b = m.index < 10, (m.index >= 3) & (m.index < 20)
        paths = [self.tmp / "up_a.csv", self.tmp / "up_b.csv"]
        for path, up in zip(paths, (up_a, up_b)):
            events.assign(lifted=up).iloc[::-1].to_csv(path, index=False)  # matched by episode number, not by row
        pc.main([str(self.a), str(self.a), "--labels", "x", "y", "--out", str(self.tmp), "--events", *map(str, paths)])
        res = json.loads((self.tmp / "paired_x_y.json").read_text())["blue_cup_lifted"]
        self.assertEqual([res[k] for k in ("n_pairs", "both", "only_a", "only_b", "neither")], [48, 7, 3, 10, 28])
        for wrong in (events.assign(lifted=up_a)[1:], events.assign(lifted=up_a, blue_cup_x=events["blue_cup_x"] + 0.01)):
            wrong.to_csv(paths[0], index=False)  # an episode is missing; another rollout
            with self.assertRaises(SystemExit):
                pc.lifted(m, paths[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
