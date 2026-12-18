"""The recording controllers of Cup Stacking, run on a kinematic arm: no simulator, general environment.

The arm follows its joint targets with a first-order lag, calibrated on the recordings (2.2 mm per step at full command).
A cup is picked up when the gripper closes around it and stands still when it is let go. This checks the logic of the
controllers, not the physics of the grasp.
"""

import importlib.util
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MATH = ROOT / "dependencies/IsaacLab/source/isaaclab/isaaclab/utils/math.py"
SOURCE = ROOT / "packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py"

pytestmark = pytest.mark.skipif(not MATH.exists(), reason="needs the IsaacLab submodule")

BASE = torch.tensor([9.0, 6.0, 0.9])
LAG = 0.122
TABLE_Z, STACKED = 0.967, 0.0922  # height of a cup's root (its rim) on the table, and on top of the other cup
FINGERTIP = 0.1034  # below the hand
RECORDER_SKIPS = 5  # steps after a reset that LeIsaac's LeRobotRecorderManager does not record (_skip_frames)
DH = [(0, 0.333, 0), (0, 0, -math.pi / 2), (0, 0.316, math.pi / 2), (0.0825, 0, math.pi / 2),
      (-0.0825, 0.384, -math.pi / 2), (0, 0, math.pi / 2), (0.088, 0, math.pi / 2)]
REST = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sm():
    """The controller module, with the real IsaacLab math and a stub for the base class of LeIsaac."""
    names = ["isaaclab", "isaaclab.utils", "isaaclab.utils.math", "leisaac", "leisaac.datagen",
             "leisaac.datagen.state_machine", "leisaac.datagen.state_machine.base", "cup_stacking_controllers"]
    saved = {name: sys.modules.get(name) for name in names}
    for name in names[:2] + names[3:7]:
        sys.modules[name] = types.ModuleType(name)
    sys.modules["leisaac.datagen.state_machine.base"].StateMachineBase = object
    _load("isaaclab.utils.math", MATH)
    yield _load("cup_stacking_controllers", SOURCE)
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def kinematics(q):
    """Hand position and rotation in the world, and its geometric Jacobian, for joint angles (7,)."""
    c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
    T = torch.tensor([[c, -s, 0, BASE[0]], [s, c, 0, BASE[1]], [0, 0, 1, BASE[2]], [0, 0, 0, 1]], dtype=torch.float64)
    axes, origins = [], []
    for (a, d, alpha), angle in zip(DH, q.tolist()):
        ct, st, ca, sa = math.cos(angle), math.sin(angle), math.cos(alpha), math.sin(alpha)
        T = T @ torch.tensor([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca],
                              [0, 0, 0, 1]], dtype=torch.float64)
        axes.append(T[:3, 2].clone())
        origins.append(T[:3, 3].clone())
    c, s = math.cos(-math.pi / 4), math.sin(-math.pi / 4)
    position = T[:3, 3] + 0.107 * T[:3, 2]
    rotation = T[:3, :3] @ torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64)
    jacobian = torch.stack([torch.cat([torch.linalg.cross(z, position - o), z]) for z, o in zip(axes, origins)], dim=1)
    return position.float(), rotation.float(), jacobian.float()


class FakeEnv:
    """One environment with the attributes that the controllers read."""

    num_envs, device, physics_dt = 1, "cpu", 1 / 60

    def __init__(self, math_module, seed=3):
        self.math = math_module
        self.cfg = SimpleNamespace(seed=seed, terminations=None)
        self.sim = SimpleNamespace(step=lambda render: None)
        names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
        self.q = torch.tensor(REST)
        data = SimpleNamespace(joint_names=names, body_names=["panda_link0", "panda_hand"],
                               root_pos_w=BASE[None], root_quat_w=torch.tensor([[math.sqrt(0.5), 0, 0, math.sqrt(0.5)]]))
        self.robot = SimpleNamespace(data=data, is_fixed_base=True, find_bodies=lambda name: ([1], [name]))
        self.robot.root_physx_view = SimpleNamespace(get_jacobians=self._jacobians)
        self.robot.write_joint_state_to_sim = lambda position, velocity: self._set(position[0, :7])
        self.robot.write_joint_position_to_sim = self._displaced
        cups = {name: SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(1, 3))) for name in ("blue_cup", "pink_cup")}

        class Scene(dict):
            env_origins = torch.zeros(1, 3)

            def update(self, dt):
                pass

        self.scene = Scene(robot=self.robot, **cups)
        self.displacements = []  # hand position before and after each one
        self.momentum = 0.0  # share of its speed that the arm keeps; above 0 it overshoots
        self.sag = 0.0  # m; the arm settles this far below its target

    def _jacobians(self):
        full = torch.zeros(1, 1, 6, 9)
        full[0, 0, :, :7] = self.jacobian
        return full

    def _set(self, q):
        self.q = q.clone()
        position, rotation, self.jacobian = kinematics(self.q)
        self.hand = position
        self.robot.data.joint_pos = torch.cat([self.q, torch.full((2,), 0.04)])[None]
        self.robot.data.body_pos_w = torch.stack([BASE, position])[None]
        self.robot.data.body_quat_w = self.math.quat_from_matrix(torch.stack([torch.eye(3), rotation]))[None]

    def _displaced(self, position, joint_ids):
        assert joint_ids == list(range(7))
        before = self.hand.clone()
        self._set(position[0])
        self.displacements.append((self.steps, before, self.hand.clone()))

    def reset(self, blue, pink):
        self._set(torch.tensor(REST))
        self.blue, self.pink = torch.tensor([*blue, TABLE_Z]), torch.tensor([*pink, TABLE_Z])
        self.held, self.closed, self.steps, self.touched = None, 0, 0, False
        self.velocity = torch.zeros(7)
        self._place()

    def _place(self):
        self.scene["blue_cup"].data.root_pos_w = self.blue[None].clone()
        self.scene["pink_cup"].data.root_pos_w = self.pink[None].clone()

    def step(self, action):
        self.steps += 1
        self.velocity = self.momentum * self.velocity + (1 - self.momentum) * LAG * (action[0, :7] - self.q)
        weight = LAG * torch.linalg.pinv(self.jacobian[:3]) @ torch.tensor([0.0, 0.0, self.sag])
        self._set(self.q + self.velocity - weight)
        off_axis = float(torch.linalg.norm(self.hand[:2] - self.blue[:2]))
        floor = self.pink[2] + STACKED if torch.linalg.norm(self.blue[:2] - self.pink[:2]) < 0.04 else torch.tensor(TABLE_Z)
        if action[0, 7] < 0:
            self.closed += 1
            if self.held is None and self.closed == 10 and off_axis < 0.015 and abs(self.hand[2] - self.blue[2] - 0.08) < 0.02:
                self.held = self.blue - self.hand
        else:
            if self.held is not None:
                self.blue[2] = floor
            self.held, self.closed = None, 0
            if off_axis > 0.015 and self.hand[2] - FINGERTIP < self.blue[2] and self.steps < 500:
                self.touched = True  # a finger at or below the rim, next to or over the wall of the cup
        if self.held is not None:
            self.blue = self.hand + self.held
            self.blue[2] = torch.maximum(self.blue[2], floor)
        self._place()


def run(sm, controller, env, blue, pink, limit=1300):
    """One attempt as in scripts/datagen/generate.py: hand positions and actions, one row per step."""
    env.reset(blue, pink)
    controller.reset()
    hands, actions = [], []
    while not controller.is_episode_done and env.steps < limit:
        hands.append(env.hand.clone())
        action = controller.get_action(env)
        actions.append(action[0].clone())
        env.step(action)
        controller.advance()
    return torch.stack(hands), torch.stack(actions)


def make(sm, name, seed=3):
    env = FakeEnv(sys.modules["isaaclab.utils.math"], seed)
    env.reset((8.9, 6.48), (9.1, 6.48))
    controller = getattr(sm, name)()
    controller.setup(env)
    return controller, env


def starts(n, seed=0):
    """Cup positions as in the recording task: ±11 cm, at least 11 cm apart."""
    generator, out = torch.Generator().manual_seed(seed), []
    while len(out) < n:
        u = 0.22 * torch.rand(4, generator=generator) - 0.11
        blue, pink = (8.90 + float(u[0]), 6.48 + float(u[1])), (9.10 + float(u[2]), 6.48 + float(u[3]))
        if math.dist(blue, pink) >= 0.11:
            out.append((blue, pink))
    return out


@pytest.mark.parametrize("name", ["CupStackingStrictStateMachine", "CupStackingPlaceStateMachine",
                                  "CupStackingRecoveryStateMachine", "CupStackingPromptStateMachine"])
def test_controller_stacks_the_cup_from_every_start(sm, name):
    controller, env = make(sm, name)
    for blue, pink in starts(12):
        run(sm, controller, env, blue, pink)
        assert controller.is_episode_done and controller.check_success(env), (blue, pink)
        assert not env.touched, (blue, pink)
        assert env.steps < 1200  # the graded episode length


def test_recovery_starts_at_rest_for_the_steps_the_recorder_drops(sm):
    controller, env = make(sm, "CupStackingRecoveryStateMachine")
    hands, actions = run(sm, controller, env, (8.85, 6.55), (9.1, 6.45))
    n = RECORDER_SKIPS
    assert torch.allclose(hands[: n + 1], hands[0].expand(n + 1, 3), atol=1e-5)  # row n is the first recorded one
    assert torch.allclose(actions[:n, :7], torch.tensor(REST).expand(n, 7), atol=1e-5)
    assert (actions[:n, 7] == 1.0).all()
    command = kinematics(actions[n, :7])[0]
    assert torch.linalg.norm(command - hands[n]) > 0.01  # the first recorded action already moves the arm
    assert torch.linalg.norm(hands[n + 20] - hands[0]) > 0.01


def test_recovery_displaces_the_hand_only_above_the_cup(sm):
    controller, env = make(sm, "CupStackingRecoveryStateMachine")
    count = []
    for blue, pink in starts(12, seed=1):
        env.displacements.clear()
        run(sm, controller, env, blue, pink)
        assert controller.check_success(env) and not env.touched
        count.append(len(env.displacements))
        for _, before, after in env.displacements:
            shift = after - before
            assert torch.linalg.norm(shift[:2]) <= controller.MAX_SHIFT + 0.002  # the Jacobian is exact for small shifts only
            assert abs(shift[2]) <= controller.MAX_SHIFT_Z + 0.002
            assert before[2] - TABLE_Z >= controller.MIN_SHIFT_HEIGHT
        steps = [s for s, _, _ in env.displacements]
        assert all((s + 1) % 2 == 0 for s in steps)  # the cameras refresh after an even number of steps
        assert all(b - a >= controller.SHIFT_INTERVAL[0] for a, b in zip(steps, steps[1:]))
    assert 2 <= sum(count) / len(count) <= 8


def test_recovery_goes_down_only_when_centered(sm):
    controller, env = make(sm, "CupStackingRecoveryStateMachine")
    blue = (8.83, 6.45)
    for _ in range(6):
        env.reset(blue, (9.1, 6.45))
        controller.reset()
        while controller._event < 1:
            env.step(controller.get_action(env))
            controller.advance()
        controller._next_shift, n = 1, len(env.displacements)  # displace the hand at the start of the approach
        for _ in range(2):  # one of two steps is followed by a new camera image
            env.step(controller.get_action(env))
            controller.advance()
        assert len(env.displacements) == n + 1
        controller._next_shift = 10_000
        height = float(env.hand[2])
        while controller._event == 1 and torch.linalg.norm(env.hand[:2] - torch.tensor(blue)) > 0.01:
            env.step(controller.get_action(env))
            controller.advance()
            assert float(env.hand[2]) > height - 0.004


def approaches(sm, name, momentum, displace=False, close_after=None):
    """Per attempt: step of the approach at which the hand arrives within 5 mm, last step of the approach, and for how many
    steps after the arrival the hand was farther away again; then the height of the hand when the gripper closes (mm)."""
    controller, env = make(sm, name)
    env.momentum = momentum
    if close_after:
        controller.CLOSE_AFTER = close_after
    out = []
    for blue, pink in starts(6, seed=2):
        env.reset(blue, pink)
        controller.reset()
        grasp_point, near = torch.tensor([*blue, TABLE_Z + 0.08]), []
        while controller._event < 2:
            if controller._event == 1:
                if displace and controller._step_count == 0:
                    controller._next_shift = 1
                near.append(float(torch.linalg.norm(env.hand - grasp_point)) <= 0.005)
            env.step(controller.get_action(env))
            controller.advance()
        arrival = near.index(True) + 1
        out.append((arrival, len(near), near[arrival:].count(False), 1000 * (float(env.hand[2]) - TABLE_Z)))
    return [list(column) for column in zip(*out)]


# With momentum 0.9 the hand overshoots the grasp point, as in the simulator. With a long delay it leaves the 5 mm again
# before the gripper closes, which must not restart the count.
@pytest.mark.parametrize(("momentum", "close_after"), [(0.0, 5), (0.9, 5), (0.9, 15)])
def test_recovery_closes_the_gripper_a_fixed_time_after_the_arrival(sm, momentum, close_after):
    arrival, last, away_again, _ = approaches(sm, "CupStackingRecoveryStateMachine", momentum, True, close_after)
    assert last == [max(40, n + close_after - 1) for n in arrival]
    assert max(last) > 40  # not only the minimum of the phase
    assert (max(away_again) > 0) == (close_after == 15)


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_recovery_closes_the_gripper_as_low_as_v2_does(sm, momentum):
    """Also after a displacement during the approach, which makes the descent longer than the 40 steps of v2."""
    v2 = approaches(sm, "CupStackingPlaceStateMachine", momentum)[3]
    v3 = approaches(sm, "CupStackingRecoveryStateMachine", momentum, displace=True)[3]
    assert min(v2) - 2.0 < min(v3) and max(v3) < max(v2) + 1.0


def test_recovery_actions_lead_back_to_the_cup(sm):
    """Every recorded action before the gripper closes points to where the hand has to go, also right after a displacement."""
    controller, env = make(sm, "CupStackingRecoveryStateMachine")
    blue = (8.83, 6.56)
    hands, actions = run(sm, controller, env, blue, (9.1, 6.45))
    close = int((actions[:, 7] < 0).float().argmax())
    hover = torch.tensor([*blue, TABLE_Z + 0.15])
    checked = 0
    for t in range(controller.REST_STEPS, close):
        way, command = hover - hands[t], kinematics(actions[t, :7])[0] - hands[t]
        if torch.linalg.norm(way) < 0.02:
            break
        assert torch.dot(way, command) / (torch.linalg.norm(way) * torch.linalg.norm(command)) > 0.95
        checked += 1
    assert checked > 100
    assert torch.linalg.norm(hands[close, :2] - torch.tensor(blue)) < 0.006


def test_recovery_states_vary_and_v2_states_do_not(sm):
    spread = {}
    for name in ("CupStackingPlaceStateMachine", "CupStackingRecoveryStateMachine"):
        controller, env = make(sm, name)
        hands = torch.stack([run(sm, controller, env, (8.85, 6.52), (9.1, 6.45))[0][100] for _ in range(12)])
        spread[name] = float(hands[:, :2].std(0).max())
    assert spread["CupStackingPlaceStateMachine"] < 0.002
    assert spread["CupStackingRecoveryStateMachine"] > 0.008


def test_recovery_uses_the_global_random_numbers_as_v2_does(sm):
    """The start states of a recording follow from the global generator, so v3 must draw from it exactly as v2 does."""
    states = []
    for name in ("CupStackingPlaceStateMachine", "CupStackingRecoveryStateMachine"):
        controller, env = make(sm, name)
        torch.manual_seed(7)
        for blue, pink in starts(3):
            run(sm, controller, env, blue, pink)
        states.append(torch.get_rng_state())
    assert torch.equal(*states)


def test_recovery_displacements_follow_from_seed_and_attempt(sm):
    def shifts(seed, attempts):
        controller, env = make(sm, "CupStackingRecoveryStateMachine", seed)
        out = []
        for _ in range(attempts):
            env.displacements.clear()
            torch.manual_seed(0)  # same gripper yaw
            run(sm, controller, env, (8.85, 6.52), (9.1, 6.45))
            out.append([after - before for _, before, after in env.displacements])
        return out

    first, again, other = shifts(3, 2), shifts(3, 2), shifts(4, 1)
    assert all(torch.equal(a, b) for x, y in zip(first, again) for a, b in zip(x, y))
    assert not torch.allclose(first[0][0], first[1][0])
    assert not torch.allclose(first[0][0], other[0][0])


def carry(sm, name, sag):
    """Steps of the carry phase when the arm settles `sag` m too low in this phase, and whether the attempt succeeds."""
    controller, env = make(sm, name)
    env.reset((8.92, 6.54), (9.05, 6.52))
    controller.reset()
    steps = 0
    while not controller.is_episode_done:
        carrying = controller._event == controller._CARRY
        env.sag = sag if carrying else 0.0
        steps += carrying
        env.step(controller.get_action(env))
        controller.advance()
    return steps, controller.check_success(env)


def test_prompt_controller_does_not_wait_for_an_arm_that_settles_too_low(sm):
    cap = sm.CupStackingRecoveryStateMachine.PHASE_LIMITS[sm.CupStackingRecoveryStateMachine._CARRY][1]
    v3, v4 = ({sag: carry(sm, name, sag) for sag in (0.0, 0.006, 0.012)}
              for name in ("CupStackingRecoveryStateMachine", "CupStackingPromptStateMachine"))
    assert all(success for result in (v3, v4) for _, success in result.values())
    assert v3[0.0][0] < 120 and v3[0.006][0] == cap  # 6 mm is outside the 5 mm of v3
    assert v4[0.0][0] <= v3[0.0][0] and v4[0.006][0] <= v3[0.0][0] + 5
    assert v4[0.012][0] == cap  # more than 1 cm too low is still an error


def test_prompt_controller_still_centers_the_cup(sm):
    controller, _ = make(sm, "CupStackingPromptStateMachine")
    tolerance = controller.PHASE_LIMITS[controller._CARRY][2]
    error = controller._carry_error(torch.tensor([[0.006, 0.0, 0.0], [0.003, 0.004, 0.0], [0.0, 0.0, -0.009], [0.0, 0.0, 0.011]]))
    assert (error <= tolerance + 1e-6).tolist() == [False, True, True, False]


def test_a_skipped_attempt_keeps_its_displacements(sm):
    """cp_tools/replay_attempts.py skips attempts and tells the controller the number of the one that runs."""
    def shifts(numbers, name):
        controller, env = make(sm, name)
        out = []
        for number in numbers:
            env.displacements.clear()
            if number:
                env.attempt_number = number
            torch.manual_seed(0)
            run(sm, controller, env, (8.85, 6.52), (9.1, 6.45))
            out.append([after - before for _, before, after in env.displacements])
        return out

    recorded = shifts([None] * 3, "CupStackingRecoveryStateMachine")
    (again,) = shifts([3], "CupStackingPromptStateMachine")
    assert len(again) == len(recorded[2]) and all(torch.equal(a, b) for a, b in zip(again, recorded[2]))
    assert not torch.allclose(again[0], recorded[0][0])
