#!/usr/bin/env python3
"""Tests of cp_tools/rollout_record.py and cp_tools/replay_attempts.py with a fake environment (no simulator).

  .venv/bin/python -I cp_tools/analysis/tests/test_rollout_record.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import replay_attempts as ra  # noqa: E402
import rollout_record as rr  # noqa: E402


class Scene(dict):
    pass


class FakeEnv:
    """Cups move 1 m per step. Env 0 succeeds at step 5, env 1 times out at step 9; both reset by themselves."""

    device = "cpu"

    def __init__(self, num_envs: int = 2, random_start: bool = False):
        self.num_envs, self.random_start, self.t, self.closed = num_envs, random_start, 0, False
        self.cfg = NS(tracked_object_names=["blue_cup", "pink_cup"])
        self.pos = torch.zeros(num_envs, 3)
        quat = torch.tensor([[1.0, 0, 0, 0]]).repeat(num_envs, 1)
        robot = NS(body_names=["panda_link0", "panda_hand"],
                   data=NS(body_pos_w=torch.ones(num_envs, 2, 3), joint_pos=torch.zeros(num_envs, 9),
                           body_quat_w=quat[:, None].repeat(1, 2, 1)))
        pink = torch.full((num_envs, 3), 2.0)
        self.scene = Scene(robot=robot, blue_cup=NS(data=NS(root_pos_w=self.pos, root_quat_w=quat)),
                           pink_cup=NS(data=NS(root_pos_w=pink, root_quat_w=quat)))
        self.scene.env_origins = torch.tensor([[0.0, 0, 0], [15.0, 0, 0]])[:num_envs]

    def obs(self):
        image = torch.full((self.num_envs, 48, 64, 3), self.t * 10 % 255, dtype=torch.uint8)
        return {"policy": {"front": image, "wrist": image}}

    def reset(self):
        self.t = 0
        self.pos[:] = torch.rand(self.num_envs, 3) if self.random_start else 0
        return self.obs(), {}

    def step(self, action):
        self.t += 1
        self.pos += 1
        terminated, truncated = torch.zeros(2, self.num_envs, dtype=torch.bool)
        if not self.random_start:
            terminated[0] = self.t == 5
            truncated[1] = self.t == 9
            if terminated[0]:
                self.pos[0] = -99  # the state after the reset is not part of the episode
        return self.obs(), 0, terminated, truncated, {}

    def close(self):
        self.closed = True


def video_size(path: Path) -> str:
    return subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
         "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()


class TestRolloutRecord(unittest.TestCase):
    def test_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, env = Path(tmp), FakeEnv()
            rr.RolloutObserver(env, out)
            for start in (0, 2):
                env._rollout_episode_ids = [start, start + 1]
                env.reset()
                for i in range(9):
                    env.step(torch.full((2, 8), float(i)))
            env._rollout_episode_ids = [4, 5]  # aborted after one step
            env.reset()
            env.step(torch.zeros(2, 8))
            env.close()
            self.assertTrue(env.closed)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted(f"ep_{i:03d}.{e}" for i in range(6) for e in ("mp4", "npz")))
            success, timeout, aborted = (np.load(out / f"ep_{i:03d}.npz") for i in (0, 1, 4))
            self.assertEqual(success["blue_cup"][:, 0].tolist(), [0, 1, 2, 3, 4])  # state before each step
            self.assertEqual(success["action"][:, 0].tolist(), [0, 1, 2, 3, 4])
            self.assertEqual(timeout["blue_cup"].shape, (9, 3))
            self.assertEqual(timeout["blue_cup"][0].tolist(), [-15, 0, 0])  # env-local
            flags = [(bool(e["terminated"]), bool(e["truncated"])) for e in (success, timeout, aborted)]
            self.assertEqual(flags, [(True, False), (False, True), (False, False)])
            self.assertEqual(video_size(out / "ep_000.mp4"), "128,48,3")  # reset frame + every 2nd step
            self.assertEqual(video_size(out / "ep_001.mp4"), "128,48,5")

    def test_reset_without_steps_leaves_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv()
            rr.RolloutObserver(env, Path(tmp))
            env.reset()
            env.close()
            self.assertEqual(list(Path(tmp).iterdir()), [])


class TestReplayAttempts(unittest.TestCase):
    def record(self, env, attempts: int) -> list[list[float]]:
        """The loop of generate.py: each attempt draws its start at reset, then one gripper yaw."""
        starts = []
        env.reset()
        for _ in range(attempts):
            starts.append(env.pos[0].tolist())
            torch.empty(1).uniform_(-0.15, 0.15)
            for _ in range(3):
                env.step(torch.zeros(1, 8))
            env.reset()
        env.close()
        return starts

    def test_same_start_states(self):
        torch.manual_seed(3)
        recorded = self.record(FakeEnv(1, random_start=True), 10)
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(3)
            env = FakeEnv(1, random_start=True)
            ra.AttemptReplayer(env, Path(tmp), ra.AttemptSkipper(env, [1, 4, 9]), video=False)
            replayed = self.record(env, 3)
            self.assertEqual(replayed, [recorded[i - 1] for i in (1, 4, 9)])
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["ep_001.npz", "ep_004.npz", "ep_009.npz"])
            trace = np.load(Path(tmp) / "ep_004.npz")
            self.assertEqual(trace["blue_cup_quat"].shape, (3, 4))
            self.assertEqual(trace["hand_quat"].shape, (3, 4))


if __name__ == "__main__":
    unittest.main()
