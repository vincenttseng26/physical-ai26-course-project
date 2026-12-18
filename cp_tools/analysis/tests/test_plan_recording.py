#!/usr/bin/env python3
"""Tests of plan_recording.py with synthetic start positions (no GPU, no dataset).

  .venv/bin/python -I cp_tools/analysis/tests/test_plan_recording.py
"""
from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "cp_tools"))
import plan_recording as pr  # noqa: E402

PAIR_SPEC = """
@prefix cp:   <http://taica.course/cp/ontology#> .
@prefix spec: <http://taica.course/cp/spec/test#> .
spec:axis a cp:RelativePositionAxis ; cp:hasRequirement spec:req .
spec:req a cp:RelativePositionRequirement ;
    cp:objectName "pink_cup" ; cp:referenceObjectName "blue_cup" ;
    cp:offsetXMin 0.0 ; cp:offsetXMax 0.4 ; cp:offsetYMin -0.2 ; cp:offsetYMax 0.2 ;
    cp:numBinsOffsetX 2 ; cp:numBinsOffsetY 2 ; cp:minSeparation 0.2 ;
    cp:minEpisodesPerCell 2 .
"""


def starts_at(*offsets: tuple[float, float]) -> np.ndarray:
    """Blue cup at one place, pink cup at the given offsets from it."""
    return np.array([[8.9, 6.5, 8.9 + dx, 6.5 + dy] for dx, dy in offsets])


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spec = Path(self.tmp.name) / "pair.ttl"
        self.spec.write_text(PAIR_SPEC)

    def test_reads_our_specs(self):
        blue, pink, pair = pr.read_grids([REPO / "my_specs/cup_stacking/object_pose.ttl", self.spec])
        self.assertEqual((blue.name, blue.x, blue.y, blue.bins, blue.minimum), ("blue_cup", (8.8, 9.0), (6.38, 6.58), (4, 4), 3))
        self.assertEqual((pink.name, pink.x, len(pink.required())), ("pink_cup", (9.0, 9.2), 16))
        self.assertEqual((pair.name, pair.separation, pair.minimum), ("pink_cup from blue_cup", 0.2, 2))
        self.assertEqual(pair.required().tolist(), [1, 3])  # centres at x = 0.1 are 14 cm away, at x = 0.3 they are 32 cm away

    def test_same_cells_as_the_verifier(self):
        from data_verification.grid import lattice_index

        (pair,) = pr.read_grids([self.spec])
        rng = np.random.default_rng(0)
        points = np.round(rng.uniform((-0.05, -0.25), (0.45, 0.25), (500, 2)), 6)
        # the corners and the inner edge, where the rule matters
        points = np.vstack([points, [(0, -0.2), (0.4, 0.2), (0.2, 0.0), (0.4, -0.2), (0.0, 0.2)]])
        starts = np.hstack([np.zeros((len(points), 2)), points])
        want = []
        for x, y in points:
            i = lattice_index(Decimal(str(x)), Decimal("0"), Decimal("0.4"), 2)
            j = lattice_index(Decimal(str(y)), Decimal("-0.2"), Decimal("0.2"), 2)
            want.append(j * 2 + i if 0 <= i < 2 and 0 <= j < 2 else -1)
        np.testing.assert_array_equal(pair.cells(starts), want)
        self.assertIn(-1, want)

    def test_attempts_needed(self):
        grids = pr.read_grids([self.spec])
        low, high, near = (0.3, -0.1), (0.3, 0.1), (0.1, 0.1)
        none = np.empty((0, 4))
        self.assertEqual(pr.attempts_needed(grids, none, starts_at(low, near, low, high, high, low)), 5)
        self.assertEqual(pr.attempts_needed(grids, starts_at(low, high, high), starts_at(high, high, low, low)), 3)
        self.assertEqual(pr.attempts_needed(grids, starts_at(low, low, high, high), starts_at(near)), 0)
        self.assertEqual(pr.attempts_needed(grids, none, starts_at(low, low, high)), math.inf)

    def test_ranks_the_seeds(self):
        low, high = (0.3, -0.1), (0.3, 0.1)
        replays = {1: starts_at(low, low, low, high), 2: starts_at(high, low, high, low), 3: starts_at(low, high, low, high, )[[0, 2, 1, 3]],
                   4: starts_at(high, low, low, low)}
        existing = pd.DataFrame(starts_at(low), columns=pr.COLUMNS)
        out = Path(self.tmp.name) / "new/plan.json"
        with mock.patch.object(pr, "replay_starts", lambda seed, n, cfg: replays[seed][:n]) as _, \
                mock.patch.object(pr, "dataset_starts", lambda path: existing):
            code = pr.main(["--specs", str(self.spec), "--existing", "x", "--seeds", "1-3,4", "--attempts", "4", "--json", str(out)])
        self.assertEqual(code, 0)
        got = [(r["seed"], r["attempts_needed"], r["cells_missing_after_all"]) for r in json.loads(out.read_text())]
        self.assertEqual(got, [(2, 3, 0), (3, 4, 0), (1, None, 1), (4, None, 1)])

    def test_random_starts_follow_the_rules_of_the_task(self):
        cfg = {**pr.env_constants(), "CUP_XY_OFFSET_RANGE": (-0.1, 0.1)}
        starts = pr.random_starts(np.random.default_rng(1), 20_000, cfg)
        offsets = starts - [*cfg["BLUE_CUP_NOMINAL_POS"][:2], *cfg["PINK_CUP_NOMINAL_POS"][:2]]
        self.assertEqual(starts.shape, (20_000, 4))
        self.assertLessEqual(np.abs(offsets).max(), 0.1 + 1e-9)
        np.testing.assert_array_less(0.098, np.abs(offsets).max(axis=0))  # the whole range is used
        distance = np.hypot(starts[:, 2] - starts[:, 0], starts[:, 3] - starts[:, 1])
        self.assertGreaterEqual(distance.min(), cfg["CUP_MIN_DISTANCE"])
        self.assertLess(distance.min(), cfg["CUP_MIN_DISTANCE"] + 0.002)

    def test_chance_to_fill(self):
        # two cells that a start falls into with probability 1/2 each: 4 episodes give 2 and 2 in 6 of 16 cases
        half = pr.Grid("blue_cup", "blue_cup", None, (8.8, 9.0), (6.38, 6.58), (2, 1), 2)
        cfg = {"BLUE_CUP_NOMINAL_POS": (8.9, 6.48, 0), "PINK_CUP_NOMINAL_POS": (9.1, 6.48, 0),
               "CUP_XY_OFFSET_RANGE": (-0.1, 0.1), "CUP_MIN_DISTANCE": 0.0}
        none, one = np.empty((0, 4)), np.array([[8.85, 6.5, 9.1, 6.5]])
        self.assertAlmostEqual(pr.chance_to_fill([half], none, 4, cfg), 6 / 16, delta=0.015)
        self.assertAlmostEqual(pr.chance_to_fill([half], one, 4, cfg), 10 / 16, delta=0.015)  # the other cell needs 2 or 3 of the 4
        self.assertEqual(pr.chance_to_fill([half], none, 3, cfg), 0)
        never = pr.Grid("pink_cup", "pink_cup", None, (9.3, 9.4), (6.38, 6.58), (1, 1), 1)  # outside the range of the starts
        self.assertEqual(pr.chance_to_fill([half, never], none, 4, cfg), 0)

    def test_chance_needs_neither_seeds_nor_gpu(self):
        out = io.StringIO()
        with mock.patch.object(pr, "replay_starts", side_effect=AssertionError("needs a GPU")), redirect_stdout(out):
            self.assertEqual(pr.main(["--specs", str(self.spec), "--chance", "1,60"]), 0)
        self.assertIn("\n  1 random episodes fill every cell with a probability of 0%\n", out.getvalue())
        self.assertIn("\n  60 random episodes fill every cell with a probability of 100%\n", out.getvalue())
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            pr.main(["--specs", str(self.spec)])

    def test_offset_replaces_the_recording_range(self):
        seen = {}
        with mock.patch.object(pr, "replay_starts", lambda seed, n, cfg: seen.update(cfg) or starts_at((0.3, 0.1))):
            pr.main(["--specs", str(self.spec), "--seeds", "7", "--attempts", "1", "--offset", "0.16"])
        self.assertEqual(seen["CUP_XY_OFFSET_RANGE"], (-0.16, 0.16))


if __name__ == "__main__":
    unittest.main()
