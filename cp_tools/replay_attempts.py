"""Run chosen attempts of an earlier recording again, and film them or record them anew.

scripts/datagen/generate.py keeps successful attempts only: a failed one leaves a log line and nothing else.
Its start state (cup positions, lighting, gripper yaw) follows from --seed and its number, so this script resets
the environment until that attempt comes up and lets scripts/datagen/generate.py run it. The displacements of v3 and
v4 follow from the same two numbers. All flags go to generate.py. Two uses, which can be combined:

1. With ROLLOUT_RECORD_DIR, it writes the same ep_XXX.mp4 / ep_XXX.npz as cp_tools/rollout_record.py, with XXX the
   attempt number in the recording's "[Data Usage]XXX/..." lines. The trace also holds the orientation of the cups and
   the hand.
2. With --record, generate.py saves the successful ones of these attempts as a new dataset. Here its "[Data Usage]" lines
   count from 1.

Usage (simulator shell, repository root):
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


class AttemptSkipper:
    """Makes env.reset go on to the next wanted attempt."""

    def __init__(self, env, attempts: list[int]):
        if env.num_envs != 1:
            raise ValueError("replay needs --num_envs 1")
        self.env, self.wanted, self.attempt = env, list(attempts), 0
        self._reset, env.reset = env.reset, self.reset

    def reset(self, *args, **kwargs):
        import torch

        target = self.wanted.pop(0) if self.wanted else None
        while True:
            # The first reset ends the attempt that has just run, and the recorder saves it. A skipped attempt has no
            # frames, so the recorder saves nothing at the resets after it.
            result = self._reset(*args, **kwargs)
            self.attempt += 1
            if target is None or self.attempt >= target:
                break
            # A skipped attempt still has to consume its gripper-yaw draw (CupStackingStateMachine).
            torch.empty(1, device=self.env.device).uniform_()
        self.env.attempt_number = self.attempt  # read by CupStackingRecoveryStateMachine for its displacements
        return result


class AttemptReplayer(RolloutObserver):
    """Films the attempts that an AttemptSkipper selects."""

    def __init__(self, env, out: Path, skipper: AttemptSkipper, video: bool = True):
        super().__init__(env, out, video)
        self.skipper = skipper

    def episode_ids(self):
        return [self.skipper.attempt]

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
    if not wanted or not (out or "--record" in sys.argv):
        sys.exit("set REPLAY_ATTEMPTS to the attempt numbers, e.g. 11,15, and ROLLOUT_RECORD_DIR to a folder for videos and "
                 "traces, or pass --record to save a dataset")
    if any(a.startswith(("--num_demos", "--resume")) for a in sys.argv[1:]):
        sys.exit("do not pass --num_demos or --resume")
    attempts = sorted({int(v) for v in wanted.split(",")})
    out_dir = Path(out).resolve() if out else None
    if out_dir is not None:
        if any(out_dir.glob("ep_*")):
            sys.exit(f"{out_dir} already contains a recording")
        out_dir.mkdir(parents=True, exist_ok=True)
    video = os.environ.get("ROLLOUT_RECORD_VIDEO", "1") != "0"
    make = gym.make

    def make_replayed(*args, **kwargs):
        env = make(*args, **kwargs)
        skipper = AttemptSkipper(env.unwrapped, attempts)
        if out_dir is not None:
            AttemptReplayer(env.unwrapped, out_dir, skipper, video)
        print(f"[replay] attempts {attempts}" + (f" -> {out_dir}" if out_dir else ""), flush=True)
        return env

    gym.make = make_replayed
    script = ROOT / "scripts" / "datagen" / "generate.py"
    sys.argv[0] = str(script)
    sys.argv += ["--num_demos", str(len(attempts))]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
