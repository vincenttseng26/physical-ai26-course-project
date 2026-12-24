"""State machine for Cube Sorting: picks up the cube and puts it on the platform of its color.

It is the Cup Stacking controller of iteration 4 (``CupStackingPromptStateMachine``) with other objects and heights: the
hand is displaced at random times before the grasp and the recording shows how the controller corrects it.
"""

from __future__ import annotations

import torch

from simulator.datagen.state_machine.cup_stacking import CupStackingPromptStateMachine, _constant_gripper

_GRIPPER_CLOSE = -1.0
PLATFORMS = ("red_platform", "green_platform", "blue_platform")  # by color index, see tasks/cube_sorting/layout.py


class CubeSortingStateMachine(CupStackingPromptStateMachine):
    pick_name = "cube"

    # Heights of the hand above the center of the cube, m. Its fingertips are 0.112 below the hand.
    HOVER_Z_OFFSET = 0.17
    GRASP_Z_OFFSET = 0.10
    MIN_SHIFT_HEIGHT = 0.155  # fingertips 2 cm above the cube
    LIFT = 0.12  # how far phase 3 raises the hand

    # Heights of the center of the cube above the center of the platform, m.
    CARRY_HEIGHT = 0.12
    STACKED_HEIGHT = 0.0275

    PHASE_LIMITS = (
        *CupStackingPromptStateMachine.PHASE_LIMITS[:3],  # 0 hover, 1 approach, 2 close
        (20, 100, 0.010),  # 3 lift to a fixed height
        *CupStackingPromptStateMachine.PHASE_LIMITS[4:],  # 4 carry, 5 lower, 6 open, 7 move up
    )

    def __init__(self) -> None:
        super().__init__()
        self._lift_from_w: torch.Tensor | None = None

    def setup(self, env) -> None:
        if env.num_envs != 1:
            raise ValueError("Cube Sorting is recorded with one environment: the target platform differs between environments")
        self.STRICT_SUCCESS = False  # success_mask below replaces the check of Cup Stacking
        super().setup(env)

    def success_mask(self, env) -> torch.Tensor:
        """The success term of the task itself. generate.py has removed it from the running environment."""
        term = type(env.cfg.terminations)().success
        return term.func(env, **term.params)

    def _phase_lift_blue(self, cube_pos_w, num_envs, device):
        if self._lift_from_w is None:
            self._lift_from_w = self._hand_pos_w.clone()
        target_pos_w = self._lift_from_w.clone()
        target_pos_w[:, 2] += self.LIFT
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def reset(self) -> None:
        super().reset()
        self._lift_from_w = None
        layouts = getattr(self._env, "sorting_layouts", None)
        if layouts and layouts[0] is not None:
            self.place_name = PLATFORMS[layouts[0].color]
