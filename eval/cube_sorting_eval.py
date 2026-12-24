"""Evaluation of Cube Sorting: 180 episodes with seed 42 are 20 of each of the 9 combinations of cube color and slot.

The scene, the success check and the episode length are those of the task. All ranges lie inside the recorded ones. What a
recording can miss are combinations, and with them whole arrangements of the three platforms. Episode i is the same for every
policy.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cube_sorting.cube_sorting_env_cfg import CubeSortingEnvCfg

configure_seed(42)


@configclass
class CubeSortingEvalEnvCfg(CubeSortingEnvCfg):
    cube_range: tuple[float, float] = (0.08, 0.04)
    platform_range: float = 0.010
    light_intensity: tuple[float, float] = (2500.0, 8000.0)
    light_temperature: tuple[float, float] = (3000.0, 6500.0)


TASK_ID = "CubeSorting-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CubeSortingEvalEnvCfg"},
)
