"""Range test: the public cup stacking evaluation with cup offsets of +-15 cm instead of +-10 cm.

The demonstrations of iterations 2 and 3 cover offsets of +-11 cm, so about 70 % of these episodes start with at least
one cup outside the training range. Everything else comes from eval/cup_stacking_eval.py: scene, robot, cameras,
success term, episode length, lighting and wording. The factors of an episode depend only on the seed and the episode
number, so episode i has the lighting and wording of episode i of the public evaluation, and its cup offsets times 1.5
(except where the cups were too close together and were drawn again).

Both cups stay on the table, which reaches from x = 8.07 to 10.60 and from y = 6.17 to 6.89 (world frame, m).

Usage: pass this file to rollout_record.py or scripts/rollout.py as --task.
"""

import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

OFFSET = 0.15  # m, in x and y, for both cups

_spec = importlib.util.spec_from_file_location(
    "cup_stacking_public_eval", Path(__file__).resolve().parents[2] / "eval/cup_stacking_eval.py")
_public = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _public
_spec.loader.exec_module(_public)


@configclass
class CupStackingRangeEvalEnvCfg(_public.CupStackingEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        pose_ranges = self.events.domain_randomize_0.params["pose_ranges"]  # the first option of the public file
        assert set(pose_ranges) == {"blue_cup", "pink_cup"}, pose_ranges
        for cup in pose_ranges.values():
            cup["x"] = cup["y"] = (-OFFSET, OFFSET)


TASK_ID = "CupStacking-RangeEval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupStackingRangeEvalEnvCfg"},
)
