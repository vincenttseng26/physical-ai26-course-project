"""One-axis test: the public cup stacking evaluation, but only one factor leaves the range of iteration 1's recording.

Iteration 1 was recorded with narrow ranges for both the cup positions and the lighting. The public evaluation widens
both, so its result cannot tell which of the two the policy fails on. The environment variable EVAL_SHIFT chooses the
one that keeps the evaluation's ranges; the other one gets the ranges of the provided recording task
(HCIS-CupStacking-SingleArm-v0):

    EVAL_SHIFT=positions   evaluation positions, recorded lighting
    EVAL_SHIFT=lighting    recorded positions, evaluation lighting

Everything else comes from eval/cup_stacking_eval.py: scene, robot, cameras, success term, episode length and wording.
The factors of an episode depend only on the seed and the episode number, so episode i keeps the wording and the
unchanged factor of episode i of the public evaluation.

Usage: pass this file to rollout_record.py or scripts/rollout.py as --task.
"""

import importlib.util
import os
import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

SHIFT = os.environ.get("EVAL_SHIFT", "")
if SHIFT not in ("positions", "lighting"):
    raise ValueError(f"set EVAL_SHIFT to the factor with the evaluation's ranges: positions or lighting, not {SHIFT!r}")

# Where the provided recording task puts the cups (environment frame, m) and how it sets the light.
RECORDED_POSITIONS = {
    "blue_cup": {"x": (8.90, 9.00), "y": (6.47, 6.57)},
    "pink_cup": {"x": (9.09, 9.12), "y": (6.45, 6.48)},
}
RECORDED_LIGHTING = {"intensity_range": (4500.0, 5500.0), "color_temperature_range": (5300.0, 5900.0)}

_spec = importlib.util.spec_from_file_location(
    "cup_stacking_public_eval", Path(__file__).resolve().parents[2] / "eval/cup_stacking_eval.py")
_public = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _public
_spec.loader.exec_module(_public)


@configclass
class CupStackingOneAxisEvalEnvCfg(_public.CupStackingEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        if SHIFT == "lighting":
            pose_ranges = self.events.domain_randomize_0.params["pose_ranges"]  # the first option of the public file
            assert set(pose_ranges) == set(RECORDED_POSITIONS), pose_ranges
            for cup, area in RECORDED_POSITIONS.items():
                start = dict(zip("xyz", getattr(self.scene, cup).init_state.pos))
                for axis, limits in area.items():
                    pose_ranges[cup][axis] = tuple(round(limit - start[axis], 4) for limit in limits)  # offsets
        else:
            light = self.events.domain_randomize_1.params  # the second option of the public file
            assert set(RECORDED_LIGHTING) <= set(light), light
            light.update(RECORDED_LIGHTING)


TASK_ID = f"CupStacking-Only{SHIFT.capitalize()}Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupStackingOneAxisEvalEnvCfg"},
)
