#!/usr/bin/env python3
"""Tests of franka.py, closed_loop.py and probe_policy.py with synthetic data, and with real recordings if present.

  .venv/bin/python -I cp_tools/analysis/tests/test_closed_loop.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import closed_loop as cl  # noqa: E402
import franka  # noqa: E402
import probe_policy as pp  # noqa: E402

DEMOS = HERE.parents[2] / "datasets/vincenttseng26/cupstack_it1"
ROLLOUTS = HERE.parents[2] / "outputs/rollout_record/act_it2"
RNG = np.random.default_rng(0)


def approaches(n, behind=0, error=0.0, keep=1.0, success=True):
    """Straight way to the cup at constant speed, then 41 steps above it. `error` m off from 40 steps before the grasp on,
    of which the share `keep` is left at the grasp."""
    out = []
    for _ in range(n):
        cup = np.array([8.9, 6.48, 0.967]) + np.append(RNG.uniform(-0.1, 0.1, 2), 0)
        way = np.clip((np.arange(242) - behind) / 200, 0, 1)[:, None]
        hand = (1 - way) * [9.0, 6.31, 1.49] + way * (cup + [0, 0, 0.1])
        angle = RNG.uniform(0, 2 * np.pi)
        hand[-41:, :2] += error * np.linspace(1, keep, 41)[:, None] * [np.cos(angle), np.sin(angle)]
        out.append(cl.Approach(hand, hand, np.tile(cup, (242, 1)), 241, success))
    return out


class TestKinematics(unittest.TestCase):
    def test_rest_pose(self):
        rest = [0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4]
        np.testing.assert_allclose(franka.hand_position(rest), [9.0, 6.3069, 1.4902], atol=1e-4)  # as in the simulator
        turned = franka.hand_position([[np.pi / 2, *rest[1:]], rest])  # joint 1 turns the arm about its base
        np.testing.assert_allclose(turned[0], [9.0 - 0.3069, 6.0, 1.4902], atol=1e-4)

    @unittest.skipUnless(DEMOS.exists(), "needs the recordings")
    def test_recorded_hand_is_at_the_cup_when_the_gripper_closes(self):
        distance = [np.linalg.norm(d.offset(d.grasp)) for d in cl.load_demonstrations(DEMOS)]
        self.assertLess(max(distance), 0.012)

    @unittest.skipUnless((ROLLOUTS / "ep_005.npz").exists(), "needs the rollouts")
    def test_against_the_simulator(self):
        with np.load(ROLLOUTS / "ep_005.npz") as t:
            error = franka.hand_position(t["joint_pos"][:, :7]) - t["hand"]
        self.assertLess(np.abs(error).max(), 1e-4)


class TestClosedLoop(unittest.TestCase):
    def test_spread_delay_and_deviation(self):
        demos, same, late = approaches(60), approaches(30), approaches(30, behind=5)
        deviation, spread = cl.at_step(demos, same, 100)
        self.assertLess(spread, 1e-6)
        self.assertLess(np.abs(deviation).max(), 1e-6)
        self.assertEqual(cl.best_delay(demos, same), 0)
        self.assertEqual(cl.best_delay(demos, late), 5)

    def test_survival(self):
        demos = approaches(60)
        for keep in (1.0, 0.5, 0.0):
            share, (low, high) = cl.survival(demos, approaches(80, error=0.02, keep=keep))
            self.assertAlmostEqual(share, keep, delta=0.02)
            self.assertTrue(low - 1e-6 <= share <= high + 1e-6)

    def test_offset_before_and_at_the_grasp(self):
        result = cl.analyse(approaches(60), approaches(40, error=0.02, keep=0.5))
        self.assertAlmostEqual(result["offset_cm"]["before"], 2.0, places=6)
        self.assertAlmostEqual(result["offset_cm"]["grasp"], 1.0, places=6)
        self.assertIn("2.00 cm 40 steps before the grasp, 1.00 cm at the grasp", cl.describe("x", result))

    def test_report_and_figure(self):
        demos = approaches(40)
        runs = approaches(20, error=0.005) + approaches(10, error=0.02, success=False)
        result = cl.analyse(demos, runs)
        self.assertEqual((result["rollouts"], result["succeeded"]), (30, 20))
        self.assertAlmostEqual(result["grasp_cm"]["failed"]["median"], 2.0, places=2)
        self.assertIn("Iteration 9: 30 rollouts (20 succeeded)", cl.describe("Iteration 9", result))
        with tempfile.TemporaryDirectory() as tmp:
            cl.plot({"a": (demos, runs), "b": (demos, runs[:20])}, Path(tmp) / "new/fig.png")
            self.assertGreater((Path(tmp) / "new/fig.png").stat().st_size, 10_000)


class TestProbe(unittest.TestCase):
    """A made-up policy whose prediction lies between what its joint state says and what its images say."""

    def setUp(self):
        self.sources = []
        for i in range(40):
            q = np.array([0, -0.6, 0, -2.2, 0, 1.7, 0.8]) + RNG.uniform(-0.12, 0.12, 7) * [1, 1, 0, 0, 0, 0, 0]
            action = np.tile([*q, 1.0], (300, 1))
            action[240:, 7] = -1
            self.sources.append({"first": 1000 * i, "action": action, "state": np.tile([*q, 0, 0], (300, 1)), "grasp": 240,
                                 "start": np.append(franka.hand_position(q)[:2], [9.1 + i / 100, 6.5]), "data": 0})

    def policy(self, share):
        def predict(states, frames):
            images = np.array([self.sources[f[1] // 1000]["state"][0, :7] for f in frames])
            q = share * images + (1 - share) * np.array(states)[:, :7]
            return np.tile(np.hstack([q, np.ones((len(q), 1))])[:, None], (1, 100, 1))
        return predict

    def test_weight_of_images(self):
        for share in (0.0, 0.4, 1.0):
            got = pp.cue_conflict(self.policy(share), self.sources, 200, 60, np.random.default_rng(0))
            self.assertAlmostEqual(got["images"], share, delta=0.02)
            self.assertEqual(got["pairs"], 60)

    def test_prediction_error(self):
        self.assertLess(pp.prediction_error(self.policy(1.0), self.sources, 50).max(), 1e-6)
        offset = lambda s, f: self.policy(1.0)(s, f) + [0.02, 0, 0, 0, 0, 0, 0, 0]  # noqa: E731
        self.assertTrue((pp.prediction_error(offset, self.sources, 50) > 0.5).all())

    def test_seen(self):
        training = np.array([s["start"] for s in self.sources[:20]])
        self.assertEqual([pp.is_seen(s["start"] + 0.003, training) for s in self.sources], [True] * 20 + [False] * 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
