"""State machine for the Franka cup-stacking task."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_BLUE_CUP_NAME = "blue_cup"
_PINK_CUP_NAME = "pink_cup"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_LIFT_Z_OFFSET = 0.25
_RELEASE_Z_OFFSET = 0.09
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)

_SUCCESS_X_RANGE = (-0.05, 0.05)
_SUCCESS_Y_RANGE = (-0.05, 0.05)

# Strict check (CupStackingStrictStateMachine): the task/eval `success` termination, blue_cup_on_top_pink_cup.
# Used only when the task's TerminationsCfg cannot be read; must match eval/cup_stacking_eval.py.
_STRICT_XY_TOLERANCE = 0.02
_STRICT_Z_RANGE = (0.08, 0.10)

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


def _task_success_thresholds(env) -> tuple[float, tuple[float, float]]:
    """(xy_tolerance, z_range) of the task's own ``success`` termination.

    scripts/datagen/generate.py replaces ``env.cfg.terminations.success`` before the env is built, so the
    live cfg no longer has the task's parameters. A fresh instance of the task's TerminationsCfg class still
    does. Falls back to the module constants (eval values) when it cannot be read.
    """
    candidates = [getattr(getattr(env.cfg, "terminations", None), "success", None)]
    try:
        candidates.append(type(env.cfg.terminations)().success)
    except Exception:  # noqa: BLE001 - any failure means "use the constants"
        pass
    for term in candidates:
        params = getattr(term, "params", None) or {}
        if "xy_tolerance" in params and "z_range" in params:
            z_low, z_high = params["z_range"]
            return float(params["xy_tolerance"]), (float(z_low), float(z_high))
    return _STRICT_XY_TOLERANCE, _STRICT_Z_RANGE

# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CupStackingStateMachine(StateMachineBase):
    """Scripted Franka policy for placing the blue cup on the pink cup.

    The cup-stacking environment inherits ``SingleArmFrankaTaskEnvCfg``.  When
    configured with the Franka keyboard/gamepad action setup, the action vector
    is:

    ``[panda_joint1, ..., panda_joint7, gripper]``.

    This state machine therefore tracks world-space waypoints internally and
    converts clipped end-effector pose errors into joint-position targets before
    returning actions.
    """

    MAX_STEPS: int = 720
    # False: v0 check, blue cup within 5 cm of the pink cup in x and y (no height check).
    # True: the task's own success term (xy tolerance and z range), see CupStackingStrictStateMachine.
    STRICT_SUCCESS: bool = False
    # What to pick up, where to put it, and the height of the hand above the first; other tasks override these.
    pick_name: str = _BLUE_CUP_NAME
    place_name: str = _PINK_CUP_NAME
    HOVER_Z_OFFSET: float = _HOVER_Z_OFFSET
    GRASP_Z_OFFSET: float = _GRASP_Z_OFFSET

    def __init__(self) -> None:
        self._strict_xy_tolerance: float = _STRICT_XY_TOLERANCE
        self._strict_z_range: tuple[float, float] = _STRICT_Z_RANGE
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._rest_joint_pos: torch.Tensor | None = None
        self._home_start_pos: torch.Tensor | None = None
        self._blue_lift_target_w: torch.Tensor | None = None
        self._pink_above_target_w: torch.Tensor | None = None
        self._pink_stack_target_w: torch.Tensor | None = None
        self._pink_retreat_target_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._event: int = 0
        self._events_dt = [
            160,  # Phase 0: Move above the blue cup
            80,  # Phase 1: Approach down to the blue cup
            20,  # Phase 2: Close gripper to grasp
            100,  # Phase 3: Lift blue cup upward
            120,  # Phase 4: Move blue cup above the pink cup
            40,  # Phase 5: Lower/place and release
            80,  # Phase 6: Move up and away
        ]

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        """Record the Franka rest-pose joint state and end-effector position."""
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing_joint_names = [
            joint_name for joint_name in _FRANKA_ARM_JOINT_NAMES if joint_name not in joint_names
        ]
        if missing_joint_names:
            raise ValueError(f"Could not find required Franka joints {missing_joint_names} in joints: {joint_names}")
        self._arm_joint_ids = [joint_names.index(joint_name) for joint_name in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find required body '{_EE_BODY_NAME}' in Franka bodies.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [joint_id + 6 for joint_id in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

        if self.STRICT_SUCCESS:
            self._strict_xy_tolerance, self._strict_z_range = _task_success_thresholds(env)
            print(
                f"[CupStackingStateMachine] strict success: |dx|,|dy| <= {self._strict_xy_tolerance}, "
                f"dz in {self._strict_z_range}"
            )

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs have the blue cup centered over and above the pink cup."""
        blue_cup_pos = env.scene[self.pick_name].data.root_pos_w - env.scene.env_origins
        pink_cup_pos = env.scene[self.place_name].data.root_pos_w - env.scene.env_origins

        if self.STRICT_SUCCESS:
            # Same test as blue_cup_on_top_pink_cup (the task and eval success termination).
            offset = blue_cup_pos - pink_cup_pos
            done = torch.all(torch.abs(offset[:, :2]) <= self._strict_xy_tolerance, dim=1)
            done = torch.logical_and(done, offset[:, 2] >= self._strict_z_range[0])
            done = torch.logical_and(done, offset[:, 2] <= self._strict_z_range[1])
            return done

        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        done = torch.logical_and(done, blue_cup_pos[:, 0] < pink_cup_pos[:, 0] + _SUCCESS_X_RANGE[1])
        done = torch.logical_and(done, blue_cup_pos[:, 0] > pink_cup_pos[:, 0] + _SUCCESS_X_RANGE[0])
        done = torch.logical_and(done, blue_cup_pos[:, 1] < pink_cup_pos[:, 1] + _SUCCESS_Y_RANGE[1])
        done = torch.logical_and(done, blue_cup_pos[:, 1] > pink_cup_pos[:, 1] + _SUCCESS_Y_RANGE[0])
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        """No direct joint override is needed for the cup-stacking phases."""

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        blue_cup_pos_w = env.scene[self.pick_name].data.root_pos_w.clone()
        pink_cup_pos_w = env.scene[self.place_name].data.root_pos_w.clone()

        device = env.device
        num_envs = env.num_envs
        step = self._step_count

        if step == 0:
            if self._event == 0:
                self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        target_quat_w = self._gripper_down_quat_w(robot, num_envs, device, robot.data.root_quat_w.dtype)
        if self._event == 0:
            target_pos_w, gripper_cmd = self._phase_move_above_target(blue_cup_pos_w, num_envs, device)
        elif self._event == 1:
            target_pos_w, gripper_cmd = self._phase_approach_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 2:
            target_pos_w, gripper_cmd = self._phase_grasp_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 3:
            target_pos_w, gripper_cmd = self._phase_lift_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_pink(pink_cup_pos_w, num_envs, device)
        elif self._event == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(pink_cup_pos_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_lift_away(pink_cup_pos_w, num_envs, device)

        # Kept for subclasses that end a phase on convergence (CupStackingStrictStateMachine);
        # storing it does not change the action.
        self._last_target_pos_w = target_pos_w
        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def _phase_move_above_target(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += self.HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[0] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target_pos_w = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target_pos_w
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += self.GRASP_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_pink(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _RELEASE_Z_OFFSET
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift_away(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def advance(self) -> None:
        """Advance the scripted timeline."""
        if self._episode_done:
            return

        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return

        self._event += 1
        self._step_count = 0
        if self._event >= len(self._events_dt):
            self._episode_done = True

    def reset(self) -> None:
        """Reset per-episode state while keeping setup-time Franka calibration."""
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._initial_ee_pos_w = None
        self._home_start_pos = None
        self._blue_lift_target_w = None
        self._pink_above_target_w = None
        self._pink_stack_target_w = None
        self._pink_retreat_target_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    # ------------------------------------------------------------------
    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos

        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self, robot, num_envs: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = self._current_hand_heading_yaw_w(robot).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            self._gripper_down_yaw_w = (base_yaw + self._gripper_down_yaw_offset_w).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    def _current_hand_heading_yaw_w(self, robot) -> torch.Tensor:
        quat_w = self._ee_quat_w(robot)
        local_x = torch.zeros(quat_w.shape[0], 3, device=quat_w.device, dtype=quat_w.dtype)
        local_y = torch.zeros_like(local_x)
        local_x[:, 0] = 1.0
        local_y[:, 1] = 1.0

        hand_x_w = quat_apply(quat_w, local_x)
        hand_y_w = quat_apply(quat_w, local_y)
        yaw_from_x = torch.atan2(hand_x_w[:, 1], hand_x_w[:, 0])
        yaw_from_y = torch.atan2(hand_y_w[:, 0], -hand_y_w[:, 1])

        x_is_horizontal = torch.linalg.norm(hand_x_w[:, :2], dim=-1) > 1e-4
        return torch.where(x_is_horizontal, yaw_from_x, yaw_from_y)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count


class CupStackingStrictStateMachine(CupStackingStateMachine):
    """Cup stacking state machine whose success check is the task's own success term.

    Keeps an episode only when the blue cup is within the termination's ``xy_tolerance`` of the pink cup in
    x and y and its root is ``z_range`` above the pink cup's root (0.02 m, 0.08-0.10 m, as in
    eval/cup_stacking_eval.py).

    Phase timing differs from ``CupStackingStateMachine`` (v0 keeps its fixed timeline). With the
    wider v1 placement the fixed budgets are too short: no saved v0 episode has a rest-to-grasp
    distance above ~0.51 m, and in a 16-attempt v1 smoke run every saved episode had the blue cup in
    the near half of its box. Phases whose hand target is fixed in the world (0 hover above blue,
    1 approach to the grasp pose, 4 carry above pink) therefore end as soon as the hand is within a
    tolerance of the target, after a minimum and before a cap (``PHASE_LIMITS``). This removes the
    systematic loss of far placements and also removes idle hovering for near placements. Phases
    whose target moves with the cup (3 lift) or cannot be reached by design (5 lower: the nested
    cup stops the hand above the release target), and the gripper phases (2, 6), keep v0's fixed
    durations. Phase 0 keeps v0's 160-step interpolation toward the hover point.
    """

    STRICT_SUCCESS: bool = True

    # Per phase: (min steps, max steps, convergence tolerance of the hand to the phase target in m,
    # or None for a fixed duration). Worst case 920 steps = 15.3 s, inside the 20 s graded episode.
    PHASE_LIMITS: tuple[tuple[int, int, float | None], ...] = (
        (160, 260, 0.010),  # 0 move above the blue cup (160-step interpolation, then hold until within 1 cm)
        (40, 160, 0.005),  # 1 approach down to the grasp pose
        (20, 20, None),  # 2 close the gripper
        (100, 100, None),  # 3 lift (target rises with the cup)
        (40, 260, 0.010),  # 4 carry above the pink cup
        (40, 40, None),  # 5 lower onto the pink cup (target below the nested height, never reached)
        (80, 80, None),  # 6 open the gripper and move up and away
    )

    def __init__(self) -> None:
        super().__init__()
        assert len(self.PHASE_LIMITS) >= len(self._events_dt)  # a subclass may add phases
        # _events_dt[0] stays 160: it is the interpolation length of phase 0.
        self._last_err: float | None = None
        self._phase_steps: list[int] = []

    def get_action(self, env) -> torch.Tensor:
        actions = super().get_action(env)
        robot = env.scene["robot"]
        # Hand-to-target distance before this step, worst env (all envs share one timeline).
        err = torch.linalg.norm(self._ee_pos_w(robot) - self._last_target_pos_w, dim=-1)
        self._last_err = float(err.max().item())
        return actions

    def advance(self) -> None:
        if self._episode_done:
            return
        self._step_count += 1
        min_steps, max_steps, tol = self.PHASE_LIMITS[self._event]
        converged = tol is not None and self._last_err is not None and self._last_err <= tol
        if self._step_count < max_steps and not (self._step_count >= min_steps and converged):
            return
        self._phase_steps.append(self._step_count)
        self._event += 1
        self._step_count = 0
        self._last_err = None
        if self._event >= len(self.PHASE_LIMITS):
            self._episode_done = True
            capped = [i for i, (n, (lo, hi, tol)) in enumerate(zip(self._phase_steps, self.PHASE_LIMITS))
                      if tol is not None and n >= hi]
            print(f"[{type(self).__name__}] phase steps {self._phase_steps} "
                  f"(total {sum(self._phase_steps)}), capped phases {capped}")

    def reset(self) -> None:
        super().reset()
        self._last_err = None
        self._phase_steps = []


class CupStackingPlaceStateMachine(CupStackingStrictStateMachine):
    """Sets the blue cup down before letting go of it (task v2). Picking it up is the same as in v1.

    Replaying failed v1 attempts (cp_tools/replay_attempts.py) showed the same sequence each time. Carrying
    ended while the hand was still moving, so the cup overshot the pink cup by about 1 cm. Lowering ended after
    its fixed 40 steps, up to 1.1 cm above the stacked height. The hand, centered on the pink cup, then opened and
    rose at once and tipped the off-center blue cup over. From phase 4 on, this class

    * steers the blue cup, not the hand, to the axis of the pink cup;
    * ends carrying once the cup is within 5 mm of its target and has slowed down;
    * lowers until the cup rests on the pink cup;
    * opens the gripper with the hand at rest, then rises centered on the blue cup.

    Random draws are the same as in v1, so a recording with the same seed has the same start states.
    """

    _CARRY = 4
    _LOWER = 5
    _OPEN = 6

    # Height of the blue cup's root above the pink cup's, in m.
    CARRY_HEIGHT = 0.17
    STACKED_HEIGHT = 0.0922  # measured after release, sd 0.0002
    PRESS = 0.003  # lowering aims this far below the stacked height, so the cup makes contact
    REST_SPEED = 0.0005  # m per step: a cup slower than this has stopped

    # Worst case 1000 steps = 16.7 s, inside the 20 s graded episode.
    PHASE_LIMITS: tuple[tuple[int, int, float | None], ...] = (
        *CupStackingStrictStateMachine.PHASE_LIMITS[:4],  # 0 hover, 1 approach, 2 close, 3 lift
        (40, 260, 0.005),  # 4 carry the cup above the pink cup
        (20, 120, 0.002),  # 5 lower it onto the pink cup
        (15, 15, None),  # 6 open the gripper, hand at rest
        (65, 65, None),  # 7 move up, centered on the blue cup
    )

    def __init__(self) -> None:
        super().__init__()
        self._prev_blue_pos_w: torch.Tensor | None = None
        self._open_hand_pos_w: torch.Tensor | None = None

    def get_action(self, env) -> torch.Tensor:
        if self._event < self._CARRY:
            return super().get_action(env)

        robot = env.scene["robot"]
        hand_pos_w = self._ee_pos_w(robot)
        blue_cup_pos_w = env.scene[self.pick_name].data.root_pos_w.clone()
        pink_cup_pos_w = env.scene[self.place_name].data.root_pos_w.clone()
        gripper = _GRIPPER_OPEN

        if self._event in (self._CARRY, self._LOWER):
            gripper = _GRIPPER_CLOSE
            cup_error = pink_cup_pos_w - blue_cup_pos_w
            if self._event == self._CARRY:
                cup_error[:, 2] += self.CARRY_HEIGHT
                err = self._carry_error(cup_error)
            else:
                err = -(cup_error[:, 2] + self.STACKED_HEIGHT)  # how far the cup still is above the stacked height
                cup_error[:, 2] += self.STACKED_HEIGHT - self.PRESS
            target_pos_w = hand_pos_w + cup_error
            self._last_err = self._error_at_rest(err, blue_cup_pos_w)
        elif self._event == self._OPEN:
            if self._step_count == 0:
                self._open_hand_pos_w = hand_pos_w.clone()
            target_pos_w = self._open_hand_pos_w
        else:
            target_pos_w = blue_cup_pos_w.clone()
            target_pos_w[:, 2] = pink_cup_pos_w[:, 2] + _LIFT_Z_OFFSET

        target_quat_w = self._gripper_down_quat_w(robot, env.num_envs, env.device, robot.data.root_quat_w.dtype)
        return self._joint_position_franka_action(
            env, target_pos_w, target_quat_w, _constant_gripper(env.num_envs, env.device, gripper)
        )

    def _carry_error(self, cup_error: torch.Tensor) -> torch.Tensor:
        """What has to fall below the tolerance of the carry phase: the distance of the cup to its target."""
        return torch.linalg.norm(cup_error, dim=-1)

    def _error_at_rest(self, err: torch.Tensor, blue_cup_pos_w: torch.Tensor) -> float:
        """Largest error over the envs; infinite while a cup still moves, so that the phase goes on."""
        previous, self._prev_blue_pos_w = self._prev_blue_pos_w, blue_cup_pos_w
        if previous is None:
            return math.inf
        speed = torch.linalg.norm(blue_cup_pos_w - previous, dim=-1).max().item()
        return float(err.max().item()) if speed <= self.REST_SPEED else math.inf

    def reset(self) -> None:
        super().reset()
        self._prev_blue_pos_w = None
        self._open_hand_pos_w = None


class CupStackingRecoveryStateMachine(CupStackingPlaceStateMachine):
    """Shows how to recover from being off the path before the grasp (task v3). Placing is the same as in v2.

    The policy trained on v1 recordings failed at the grasp. In its rollouts the hand fell about 1 cm behind the
    demonstrations within the first second and never made up for it, although the policy planned anew every 100
    steps. The recordings explain this (cp_tools/analysis/closed_loop.py, probe_policy.py):

    * For a given cup position, every demonstration has the hand at the same place at the same step, within 0.1 cm.
      The policy therefore learned to read the cup position partly from its own joint angles, and it never saw a correction.
    * The recorder drops the first 5 steps after a reset, so a demonstration starts in motion and a rollout at rest.

    Until the hand is close to the cup, this class therefore

    * keeps the arm at rest during the dropped steps;
    * moves straight towards the cup instead of following a time table, so that the action depends only on what the
      policy can observe;
    * displaces the hand by up to 3 cm at random times, at unchanged joint velocities. The displacement is not part of the
      recorded actions; what is recorded is the controller's correction, as in DART (Laskey et al., CoRL 2017).

    The displacements have their own random numbers, so a recording with the same seed has the same start states as v1 and v2.
    """

    _APPROACH = 1

    REST_STEPS = 5  # LeRobotRecorderManager._skip_frames
    MAX_SHIFT = 0.03  # m, horizontal; the largest error of the policy at the grasp was 3.3 cm
    MAX_SHIFT_Z = 0.01  # m, up or down
    SHIFT_INTERVAL = (20, 60)  # steps between two displacements
    CAMERA_PERIOD = 2  # steps between two camera images; the first observation after a displacement gets a new one
    MIN_SHIFT_HEIGHT = 0.125  # m of the hand above the cup's root (its rim), which leaves the fingertips 2 cm above the rim
    CENTERED = 0.01  # m from the axis of the cup; farther away, the hand does not go down
    # The gripper closes this many steps after the hand has come within 5 mm of the grasp point. In v1 and v2 the same 4 to 5
    # steps follow from the 40-step minimum of the approach. A displacement makes the descent longer than that minimum, and
    # a gripper that closes on arrival grasps the cup 5 mm higher: the cup was held 3 degrees askew and bounced off
    # the pink cup (3 of the 8 attempts of a first trial).
    CLOSE_AFTER = 5

    # Worst case 1065 steps = 17.8 s, inside the 20 s graded episode.
    PHASE_LIMITS: tuple[tuple[int, int, float | None], ...] = (
        (20, 320, 0.010),  # 0 move above the blue cup, at constant speed
        *CupStackingPlaceStateMachine.PHASE_LIMITS[1:],
    )

    def __init__(self) -> None:
        super().__init__()
        self._env = None
        self._seed: int = 0
        self._attempt: int = 0
        self._rng = torch.Generator()
        self._rest_joint_target: torch.Tensor | None = None
        self._rest_steps_left: int = self.REST_STEPS
        self._steps: int = 0  # since the reset
        self._next_shift: int = 0
        self._shifts: int = 0
        self._arrived: int = 0  # steps since the hand came within 5 mm of the grasp point

    def setup(self, env) -> None:
        super().setup(env)
        self._env = env
        self._seed = int(env.cfg.seed or 0)

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        if self._rest_steps_left > 0:
            if self._rest_joint_target is None:
                self._rest_joint_target = self._arm_joint_pos(robot).clone()
            return torch.cat([self._rest_joint_target, _constant_gripper(env.num_envs, env.device, _GRIPPER_OPEN)], dim=-1)

        self._hand_pos_w = self._ee_pos_w(robot).clone()
        actions = super().get_action(env)
        if self._event == self._APPROACH:
            # Counted from the first arrival on: the hand goes on to sink, and leaves the 5 mm again below the grasp point.
            if self._arrived > 0 or self._last_err <= self.PHASE_LIMITS[self._APPROACH][2]:
                self._arrived += 1
            self._last_err = 0.0 if self._arrived >= self.CLOSE_AFTER else math.inf
        # After the action has been computed: it belongs to the observation before the displacement.
        if self._event <= self._APPROACH:
            self._next_shift -= 1
            height = self._hand_pos_w[:, 2] - env.scene[self.pick_name].data.root_pos_w[:, 2]
            new_image_next = (self._steps + 1) % self.CAMERA_PERIOD == 0
            if self._next_shift <= 0 and new_image_next and bool((height >= self.MIN_SHIFT_HEIGHT).all()):
                self._displace_hand(env)
                self._next_shift = self._draw_interval()
        return actions

    def _phase_move_above_target(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += self.HOVER_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w, gripper_cmd = super()._phase_approach_blue(blue_cup_pos_w, num_envs, device)
        off_axis = torch.linalg.norm(self._hand_pos_w[:, :2] - blue_cup_pos_w[:, :2], dim=-1) > self.CENTERED
        target_pos_w[:, 2] = torch.where(off_axis, self._hand_pos_w[:, 2], target_pos_w[:, 2])
        return target_pos_w, gripper_cmd

    def _draw_interval(self) -> int:
        low, high = self.SHIFT_INTERVAL
        return int(torch.randint(low, high + 1, (1,), generator=self._rng).item())

    def _displace_hand(self, env) -> None:
        """Move the arm, at once, to where the hand is off its path: uniform in a disc, and a little up or down."""
        robot = env.scene["robot"]
        u = torch.rand(env.num_envs, 3, generator=self._rng)
        radius, angle = self.MAX_SHIFT * torch.sqrt(u[:, 0]), 2.0 * math.pi * u[:, 1]
        shift = torch.zeros(env.num_envs, 6)
        shift[:, 0], shift[:, 1] = radius * torch.cos(angle), radius * torch.sin(angle)
        shift[:, 2] = self.MAX_SHIFT_Z * (2.0 * u[:, 2] - 1.0)
        joint_pos = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            shift.to(env.device), self._ee_jacobian_root(robot)
        )
        robot.write_joint_position_to_sim(self._clamp_arm_joint_pos(robot, joint_pos), joint_ids=self._arm_joint_ids)
        self._shifts += 1

    def advance(self) -> None:
        self._steps += 1
        if self._rest_steps_left > 0:
            self._rest_steps_left -= 1
            return
        super().advance()
        if self._episode_done:
            print(f"[{type(self).__name__}] displaced the hand {self._shifts} times")

    def reset(self) -> None:
        super().reset()
        # 1 for the first attempt of a recording, as in its "[Data Usage]" lines. cp_tools/replay_attempts.py skips attempts
        # and sets the number itself.
        self._attempt = getattr(self._env, "attempt_number", self._attempt + 1)
        self._rng.manual_seed(1_000_003 * self._seed + self._attempt)
        self._rest_joint_target = None
        self._rest_steps_left = self.REST_STEPS
        self._steps = 0
        self._next_shift = self._draw_interval()
        self._shifts = 0
        self._arrived = 0


class CupStackingPromptStateMachine(CupStackingRecoveryStateMachine):
    """The v3 controller without its standstill above the pink cup (task v4).

    In v2 and v3, carrying ends when the blue cup is at rest within 5 mm of its target. For some positions of the pink
    cup the arm settles 6 to 7 mm away, almost only too low, and the cup hung still for 1 to 2.4 s until it had crept
    into the 5 mm: in 14 of the 198 episodes that v3 recorded. The policy of iteration 3, trained on demonstrations
    with the same phase, learned to wait there. cp_tools/audit_cup_stacking.py rejects such episodes.

    This class accepts a cup that rests up to 1 cm too low or too high; the next phase lowers it anyway. The rest,
    including the random draws, is the same as in v3, so cp_tools/replay_attempts.py can record a rejected attempt
    again from the same start state and with the same displacements.
    """

    CARRY_HEIGHT_TOLERANCE = 0.010  # m; sideways, the tolerance in PHASE_LIMITS applies

    def _carry_error(self, cup_error: torch.Tensor) -> torch.Tensor:
        sideways, height = torch.linalg.norm(cup_error[:, :2], dim=-1), cup_error[:, 2].abs()
        return torch.maximum(sideways, height * self.PHASE_LIMITS[self._CARRY][2] / self.CARRY_HEIGHT_TOLERANCE)
