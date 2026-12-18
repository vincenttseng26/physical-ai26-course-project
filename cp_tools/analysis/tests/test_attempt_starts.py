#!/usr/bin/env python3
"""Tests of attempt_starts.py. The replay itself needs a GPU and a local recording; it is skipped without them.

  .venv/bin/python -I cp_tools/analysis/tests/test_attempt_starts.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import attempt_starts as at  # noqa: E402

RECORDING = HERE.parents[2] / "datasets/vincenttseng26/cupstack_it2_wide_a"  # seed 3, 80 attempts
SHIFT = np.array([0.0047, -0.0039, 0.0038, 0.0028])


def random_starts(n: int = 30) -> np.ndarray:
    return np.random.default_rng(0).uniform(0, 0.2, (n, 4))


class TestMatch(unittest.TestCase):
    def test_finds_the_failed_attempts(self):
        starts = random_starts()
        want = np.ones(30, bool)
        want[[0, 7, 8, 29]] = False
        np.testing.assert_array_equal(at.match_saved(starts, starts[want] + SHIFT), want)

    def test_wrong_seed(self):
        with self.assertRaisesRegex(ValueError, "saved episodes match"):
            at.match_saved(random_starts(), np.random.default_rng(1).uniform(0, 0.2, (20, 4)))

    def test_too_few_attempts(self):
        starts = random_starts()
        with self.assertRaisesRegex(ValueError, "29 of 30"):
            at.match_saved(starts[:29], starts + SHIFT)

    def test_shift_must_be_common(self):
        starts = random_starts()
        saved = starts + SHIFT
        saved[3, 0] += 0.001
        with self.assertRaisesRegex(ValueError, "deviate"):
            at.match_saved(starts, saved)


class TestRest(unittest.TestCase):
    def test_constants_of_the_recording_task(self):
        self.assertEqual(at.env_constants(), {
            "BLUE_CUP_NOMINAL_POS": (8.90, 6.48, 1.0), "PINK_CUP_NOMINAL_POS": (9.10, 6.48, 1.0),
            "CUP_XY_OFFSET_RANGE": (-0.11, 0.11), "CUP_MIN_DISTANCE": 0.11})

    def test_failures_by_dy(self):
        df = pd.DataFrame({"blue_cup_y": 6.0, "pink_cup_y": [5.85, 5.92, 5.93, 6.0, 6.04, 6.2],
                           "saved": [False, False, True, True, True, True]})
        rows = at.failures_by_dy(df)
        self.assertEqual([(r["failed"], r["attempts"]) for r in rows], [(1, 1), (1, 2), (0, 2), (0, 1)])
        self.assertEqual([r["from_m"] for r in rows], [None, -0.10, -0.05, 0.05])

    def test_compare_shared(self):
        starts = pd.DataFrame(random_starts(4), columns=at.COLUMNS).assign(seed=3, attempt=range(1, 5))
        before = starts.assign(saved=[True, False, False, True])
        now = starts.assign(saved=[True, True, True, False])
        extra = starts.assign(seed=5, saved=True)  # attempts of another seed are not shared
        s = at.compare_shared(before, pd.concat([now, extra], ignore_index=True))
        self.assertEqual((s["attempts"], s["saved_before"], s["saved_now"], s["only_before"], s["only_now"]),
                         (4, 2, 3, 1, 2))
        self.assertAlmostEqual(s["mcnemar_p"], 1.0)
        self.assertIsNone(at.compare_shared(before, extra))
        with self.assertRaisesRegex(ValueError, "apart"):
            at.compare_shared(before, now.assign(pink_cup_x=now["pink_cup_x"] + 0.001))

    def test_replay_of_recording_a(self):
        import torch

        if not (torch.cuda.is_available() and RECORDING.exists()):
            self.skipTest("needs a GPU and the recording cupstack_it2_wide_a")
        starts = at.replay_starts(3, 80, at.env_constants())
        ok = at.match_saved(starts, at.dataset_starts(RECORDING)[at.COLUMNS].to_numpy(float))
        self.assertEqual((ok.sum(), (~ok).sum()), (68, 12))
        self.assertTrue((~ok)[[10, 14, 24]].all())  # attempts 11, 15 and 25 of the README example


if __name__ == "__main__":
    unittest.main(verbosity=2)
