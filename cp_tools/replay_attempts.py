"""Run chosen attempts of an earlier recording again, and record what happens in them.

scripts/datagen/generate.py keeps successful attempts only: a failed one leaves a log line and nothing else.
Its start state (cup positions, lighting, gripper yaw) follows from --seed and its number, so this script resets
the environment until that attempt comes up, lets scripts/datagen/generate.py run it, and writes the same
ep_XXX.mp4 / ep_XXX.npz as cp_tools/rollout_record.py, with XXX the attempt number in the recording's
"[Data Usage]XXX/..." lines. The trace also holds the orientation of the cups and the hand.

Usage (simulator shell, repository root); all flags go to generate.py, which must not record:
    REPLAY_ATTEMPTS=11,15,25 ROLLOUT_RECORD_DIR=outputs/replay/it2_a python cp_tools/replay_attempts.py \\
        --task HCIS-CupStacking-SingleArm-v1 --seed 3 --device cuda --enable_cameras --headless --step_hz 1000
Only for --num_envs 1, the setting of our recordings.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import gymnasium as gym

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollout_record import ROOT, RolloutObserver, to_numpy  # noqa: E402


class AttemptReplayer(RolloutObserver):
    """Skips to the next wanted attempt at every reset."""

    def __init__(self, env, out: Path, attempts: list[int], video: bool = True):
        super().__init__(env, out, video)
        if env.num_envs != 1:
            raise ValueError("replay needs --num_envs 1")
        self.wanted, self.attempt = list(attempts), 0
        self._env_reset, self._reset = self._reset, self._reset_to_next

    def _reset_to_next(self, *args, **kwargs):
        import torch

        target = self.wanted.pop(0) if self.wanted else None
        while True:
            result = self._env_reset(*args, **kwargs)
            self.attempt += 1
            if target is None or self.attempt >= target:
                return result
            # A skipped attempt still has to consume its gripper-yaw draw (CupStackingStateMachine).
            torch.empty(1, device=self.env.device).uniform_()

    def episode_ids(self):
        return [self.attempt]

    def _state(self):
        state = super()._state()
        scene = self.env.scene
        for name in self.env.cfg.tracked_object_names:
            state[f"{name}_quat"] = to_numpy(scene[name].data.root_quat_w)
        robot = scene["robot"]
        state["hand_quat"] = to_numpy(robot.data.body_quat_w[:, robot.body_names.index("panda_hand")])
        return state


def main() -> None:
    out, wanted = os.environ.get("ROLLOUT_RECORD_DIR"), os.environ.get("REPLAY_ATTEMPTS")
    if not out or not wanted:
        sys.exit("set ROLLOUT_RECORD_DIR to the output folder and REPLAY_ATTEMPTS to the attempt numbers, e.g. 11,15")
    if any(a.startswith(("--record", "--num_demos", "--resume")) for a in sys.argv[1:]):
        sys.exit("do not pass --record, --num_demos or --resume")
    attempts = sorted({int(v) for v in wanted.split(",")})
    out_dir = Path(out).resolve()
    if any(out_dir.glob("ep_*")):
        sys.exit(f"{out_dir} already contains a recording")
    out_dir.mkdir(parents=True, exist_ok=True)
    video = os.environ.get("ROLLOUT_RECORD_VIDEO", "1") != "0"
    make = gym.make

    def make_replayed(*args, **kwargs):
        env = make(*args, **kwargs)
        AttemptReplayer(env.unwrapped, out_dir, attempts, video)
        print(f"[replay] attempts {attempts} -> {out_dir}", flush=True)
        return env

    gym.make = make_replayed
    script = ROOT / "scripts" / "datagen" / "generate.py"
    sys.argv[0] = str(script)
    sys.argv += ["--num_demos", str(len(attempts))]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
