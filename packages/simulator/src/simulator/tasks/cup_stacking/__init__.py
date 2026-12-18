import gymnasium as gym


gym.register(
    id="HCIS-CupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingEnvCfg",
    },
)

# Iteration-2 recording variant: randomization covers eval/cup_stacking_eval.py; v0 is unchanged.
gym.register(
    id="HCIS-CupStacking-SingleArm-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_wide_env_cfg:CupStackingWideEnvCfg",
    },
)

# Iteration-3 recording variant: the v1 environment, recorded with CupStackingPlaceStateMachine.
gym.register(
    id="HCIS-CupStacking-SingleArm-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_wide_env_cfg:CupStackingWideEnvCfg",
    },
)

# Iteration-4 recording variant: the v1 environment, recorded with CupStackingRecoveryStateMachine.
gym.register(
    id="HCIS-CupStacking-SingleArm-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_wide_env_cfg:CupStackingWideEnvCfg",
    },
)

# For the iteration-4 attempts that v3 recorded with a standstill: the v1 environment, recorded with CupStackingPromptStateMachine.
gym.register(
    id="HCIS-CupStacking-SingleArm-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_wide_env_cfg:CupStackingWideEnvCfg",
    },
)
