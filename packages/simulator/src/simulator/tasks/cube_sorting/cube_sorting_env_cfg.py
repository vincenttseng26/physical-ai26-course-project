"""Cube Sorting: one cube (red, green or blue) and three platforms of these colors. Put the cube on the one of its color.

Which slot holds which platform changes between episodes, so the position alone does not tell where the cube belongs.
See ``layout.py`` for what is drawn in every episode.
"""

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets

from simulator.assets.scenes.kitchen import KITCHEN_CFG, KITCHEN_USD_PATH
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import (
    _is_explicit_rollout_reset,
    _rollout_episode_id,
    choose_object_reference_forms,
    randomize_light_conditions,
)

from .layout import ALL_COMBINATIONS, COLORS, D1_COMBINATIONS, D2_COMBINATIONS, D2_MISSING, RGB, draw_layout

TABLE_Z = 0.875
CUBE_SIZE = 0.045
PLATFORM_SIZE = (0.10, 0.10, 0.010)
CUBE_POS = (9.0, 6.42, TABLE_Z + CUBE_SIZE / 2)
SLOT_X = (8.83, 9.00, 9.17)  # left, middle, right as seen from the robot, which faces +y
SLOT_Y = 6.60
PLATFORM_Z = TABLE_Z + PLATFORM_SIZE[2] / 2
PLATFORMS = tuple(f"{color}_platform" for color in COLORS)
STACKED_HEIGHT = (CUBE_SIZE + PLATFORM_SIZE[2]) / 2  # center of the cube above the center of the platform it stands on


def _platform(color: str, slot: int) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + f"{color}_platform",
        spawn=sim_utils.CuboidCfg(
            size=PLATFORM_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=RGB[color], roughness=0.6),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(SLOT_X[slot], SLOT_Y, PLATFORM_Z)),
    )


@configclass
class CubeSortingSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = KITCHEN_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=RGB["red"], roughness=0.6),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
    )
    red_platform: RigidObjectCfg = _platform("red", 0)
    green_platform: RigidObjectCfg = _platform("green", 1)
    blue_platform: RigidObjectCfg = _platform("blue", 2)


class arrange_cube_and_platforms(ManagerTermBase):
    """Reset event: color and position of the cube, and the slots of the platforms.

    In a rollout the episode is the counted episode id, and an automatic reset restores the running episode. In a
    recording it is the number of resets so far (``env.attempt_number`` - 1 when a replay sets it).
    ``env.sorting_layouts[env_id]`` holds the current layout.
    """

    def __init__(self, cfg: EventTerm, env):
        super().__init__(cfg, env)
        self._resets = 0
        env.sorting_layouts = [None] * env.num_envs

    def __call__(self, env, env_ids, combinations, cube_range, platform_range):
        from simulator.utils.scene_factors import diffuse_shaders, object_prim_path

        import omni.usd
        from pxr import Gf

        stage = omni.usd.get_context().get_stage()
        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        for env_id in ids:
            episode = _rollout_episode_id(env, env_id)
            if episode is None or _is_explicit_rollout_reset(env) or env.sorting_layouts[env_id] is None:
                if episode is None:
                    episode = env.attempt_number - 1 if hasattr(env, "attempt_number") else self._resets
                    self._resets += 1
                env.sorting_layouts[env_id] = draw_layout(env.cfg.seed or 0, episode, combinations, cube_range, platform_range)
            layout = env.sorting_layouts[env_id]

            self._move(env, env_id, "cube", (CUBE_POS[0] + layout.cube_offset[0], CUBE_POS[1] + layout.cube_offset[1], CUBE_POS[2]))
            env.scene["cube"].write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device), torch.tensor([env_id], device=env.device))
            for color, name in enumerate(PLATFORMS):
                dx, dy = layout.platform_offsets[color]
                self._move(env, env_id, name, (SLOT_X[layout.slots[color]] + dx, SLOT_Y + dy, PLATFORM_Z))
            for shader in diffuse_shaders(stage, object_prim_path(env.scene, "cube", env_id)):
                shader.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*RGB[COLORS[layout.color]]))

    @staticmethod
    def _move(env, env_id: int, name: str, position) -> None:
        pose = torch.tensor([[*position, 1.0, 0.0, 0.0, 0.0]], device=env.device)
        pose[:, :3] += env.scene.env_origins[env_id]
        env.scene[name].write_root_pose_to_sim(pose, torch.tensor([env_id], device=env.device))


def target_platform_offset(env, cube_cfg: SceneEntityCfg) -> torch.Tensor:
    """(num_envs, 3): center of the cube minus center of the platform of the same color."""
    platforms = torch.stack([env.scene[name].data.root_pos_w for name in PLATFORMS], dim=1)
    colors = torch.tensor([layout.color if layout else 0 for layout in env.sorting_layouts], device=env.device)
    return env.scene[cube_cfg.name].data.root_pos_w - platforms[torch.arange(env.num_envs, device=env.device), colors]


def cube_on_matching_platform(
    env, cube_cfg: SceneEntityCfg, xy_tolerance: float, z_range: tuple[float, float], min_finger_opening: float, max_speed: float
) -> torch.Tensor:
    """Success: the cube stands on the platform of its color, has been let go, and is at rest."""
    offset = target_platform_offset(env, cube_cfg)
    done = torch.linalg.norm(offset[:, :2], dim=1) <= xy_tolerance
    done &= (offset[:, 2] >= z_range[0]) & (offset[:, 2] <= z_range[1])
    robot = env.scene["robot"]
    fingers = [i for i, name in enumerate(robot.data.joint_names) if "finger" in name]
    done &= (robot.data.joint_pos[:, fingers] >= min_finger_opening).all(dim=1)
    done &= torch.linalg.norm(env.scene[cube_cfg.name].data.root_lin_vel_w, dim=1) <= max_speed
    return done


SUCCESS_PARAMS = {
    "cube_cfg": SceneEntityCfg("cube"),
    "xy_tolerance": 0.04,
    "z_range": (STACKED_HEIGHT - 0.005, STACKED_HEIGHT + 0.005),
    "min_finger_opening": 0.03,  # a finger that holds the cube is at 0.0225
    "max_speed": 0.02,
}


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(func=cube_on_matching_platform, params=SUCCESS_PARAMS)


@configclass
class CubeSortingEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: CubeSortingSceneCfg = CubeSortingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up the cube and place it on the platform of the same color."
    tracked_object_names: list[str] = ["cube", *PLATFORMS]
    recorded_light_names: list[str] = ["rect_light"]
    # Listed so that the colors are recorded (object_color.<name>). The text names no color: it has to be seen.
    object_references: dict[str, dict[str, str]] = {name: {"name": name.replace("_", " ")} for name in ("cube", *PLATFORMS)}
    log_object_colors: bool = True  # in the rollout log too: the color of the cube decides where it belongs
    reference_weights: dict[str, float] = {"name": 1.0}
    task_description_template: str = "pick up the {cube} and place it on the platform of the same color."

    # What a recording draws; the evaluation (eval/cube_sorting_eval.py) stays a little inside these ranges.
    combinations: tuple = ALL_COMBINATIONS
    cube_range: tuple[float, float] = (0.09, 0.045)
    platform_range: float = 0.012
    light_intensity: tuple[float, float] = (2300.0, 8200.0)
    light_temperature: tuple[float, float] = (2900.0, 6600.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 20
        self.dynamic_reset_gripper_effort_limit = False
        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.scene.robot.init_state.pos = (9.0, 6.0, 0.9)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -0.785398,
            "panda_joint3": 0.0,
            "panda_joint4": -2.356194,
            "panda_joint5": 0.0,
            "panda_joint6": 1.570796,
            "panda_joint7": 0.785398,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }
        # From (8.30, 5.95, 1.60), beside the arm, down to (9.0, 6.45, 0.95). In the view of Cup Stacking, from the low
        # end of the table, the platforms lie behind each other and are about 8 pixels high.
        self.scene.front.offset.pos = (8.30, 5.95, 1.60)
        self.scene.front.offset.rot = (0.796006, 0.396223, -0.203904, -0.409639)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 24.0

        parse_usd_and_create_subassets(KITCHEN_USD_PATH, self)
        domain_randomization(
            self,
            random_options=[
                EventTerm(
                    func=arrange_cube_and_platforms,
                    mode="reset",
                    params={
                        "combinations": tuple(self.combinations),
                        "cube_range": self.cube_range,
                        "platform_range": self.platform_range,
                    },
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=self.light_intensity,
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=self.light_temperature,
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )


@configclass
class CubeSortingD1EnvCfg(CubeSortingEnvCfg):
    combinations: tuple = D1_COMBINATIONS


@configclass
class CubeSortingD2EnvCfg(CubeSortingEnvCfg):
    combinations: tuple = D2_COMBINATIONS


@configclass
class CubeSortingD2MissingEnvCfg(CubeSortingEnvCfg):
    combinations: tuple = D2_MISSING
