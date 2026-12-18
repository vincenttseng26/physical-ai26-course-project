"""Cup stacking, iteration-2 recording variant (task id ``HCIS-CupStacking-SingleArm-v1``).

Same scene, robot, cameras, episode length and success term as ``CupStackingEnvCfg`` (v0); only the
recording distribution changes so that it covers ``eval/cup_stacking_eval.py``:

- cup nominal positions equal to eval's (blue (8.90, 6.48, 1.0), pink (9.10, 6.48, 1.0));
- x/y offsets in (-0.11, 0.11) for both cups (eval: (-0.1, 0.1), plus a 1 cm margin), min_distance 0.11;
- RectLight intensity (2300, 8200) and colour temperature (2900, 6600) K (eval: 2500-8000, 3000-6500 K);
- reference forms name/color 0.5/0.5 (as eval).

The v0 file is left unchanged so the iteration-1 dataset stays reproducible.
"""

from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from simulator.tasks.cup_stacking.cup_stacking_env_cfg import CupStackingEnvCfg

# Nominal cup positions, identical to eval/cup_stacking_eval.py.
BLUE_CUP_NOMINAL_POS = (8.90, 6.48, 1.0)
PINK_CUP_NOMINAL_POS = (9.10, 6.48, 1.0)
# Eval offsets are (-0.1, 0.1); 1 cm margin on each side.
CUP_XY_OFFSET_RANGE = (-0.11, 0.11)
CUP_MIN_DISTANCE = 0.11
# Eval: intensity 2500-8000, colour temperature 3000-6500 K; small margin on each side.
LIGHT_INTENSITY_RANGE = (2300.0, 8200.0)
LIGHT_COLOR_TEMPERATURE_RANGE = (2900.0, 6600.0)


@configclass
class CupStackingWideEnvCfg(CupStackingEnvCfg):
    """Cup stacking with a recording distribution that covers the evaluation distribution."""

    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        # Set the nominal poses before the v0 __post_init__ runs, so parse_usd_and_create_subassets and the
        # rest see the same order as eval/ (where the poses are class defaults). default_root_state, which
        # reset_objects_apart offsets from, is built from init_state.
        self.scene.blue_cup.init_state.pos = BLUE_CUP_NOMINAL_POS
        self.scene.pink_cup.init_state.pos = PINK_CUP_NOMINAL_POS

        super().__post_init__()

        # leisaac's domain_randomization() stores each option as events.domain_randomize_<idx>. v0 registered
        # exactly three (objects, light, reference forms) in this order, so passing three again overwrites them:
        # only the wide events are active, none of v0's remain.
        xy = CUP_XY_OFFSET_RANGE
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    pose_ranges={
                        "blue_cup": {"x": xy, "y": xy, "z": (0.0, 0.0)},
                        "pink_cup": {"x": xy, "y": xy, "z": (0.0, 0.0)},
                    },
                    min_distance=CUP_MIN_DISTANCE,
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=LIGHT_INTENSITY_RANGE,
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=LIGHT_COLOR_TEMPERATURE_RANGE,
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
        assert not hasattr(self.events, "domain_randomize_3"), "v0 registered more randomization events than expected"
