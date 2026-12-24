"""Cube Sorting: put the cube on the platform of its own color. The place of that platform changes between episodes.

One task, three recording variants. A combination is (color of the cube, slot of the platform of that color):

    HCIS-CubeSorting-SingleArm-v0      all 9 combinations   (dataset D3, and the evaluation)
    HCIS-CubeSortingD1-SingleArm-v0    3 combinations: every color has one slot
    HCIS-CubeSortingD2-SingleArm-v0    6 combinations: every color has two slots, every slot two colors
"""

import gymnasium as gym

for _variant, _config in (("", "CubeSortingEnvCfg"), ("D1", "CubeSortingD1EnvCfg"), ("D2", "CubeSortingD2EnvCfg")):
    gym.register(
        id=f"HCIS-CubeSorting{_variant}-SingleArm-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.cube_sorting_env_cfg:{_config}"},
    )
