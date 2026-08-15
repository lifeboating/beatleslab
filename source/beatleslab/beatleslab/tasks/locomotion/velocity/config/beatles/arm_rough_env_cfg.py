# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arm wheeled-leg locomotion on multi-terrain with Isaac Lab terrain-level curriculum."""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass

import beatleslab.tasks.locomotion.velocity.mdp as mdp
from beatleslab.terrains import ROUGH_TERRAINS_CFG

from .arm_flat_env_cfg import BeatlesArmFlatEnvCfg, BeatlesArmFlatEnvCfg_PLAY

# Play-only: inverted pyramid stairs (= descending into a pit / 下台阶).
_STAIRS_DOWN_PLAY_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=5,
    num_cols=5,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=1.0,
            step_height_range=(0.04, 0.10),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)


def _configure_arm_rough_terrain(env_cfg, *, for_play: bool = False) -> None:
    """Generator terrain + native terrain_levels curriculum (parallel types, row difficulty)."""
    # Copy: do not mutate the module-level ROUGH_TERRAINS_CFG singleton.
    if for_play:
        # curriculum=True: each column is a fixed sub-terrain type (incl. upright stairs),
        # rows vary difficulty — easier to inspect stairs + slopes + rough in one play.
        terrain_gen_cfg = ROUGH_TERRAINS_CFG.replace(curriculum=True, num_rows=5, num_cols=20)
    else:
        terrain_gen_cfg = ROUGH_TERRAINS_CFG.replace(curriculum=True)

    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = terrain_gen_cfg
    # Train: start on easiest rows. Play: sample all difficulty rows.
    env_cfg.scene.terrain.max_init_terrain_level = None if for_play else 0
    if for_play:
        env_cfg.curriculum.terrain_levels = None
    else:
        env_cfg.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class BeatlesArmRoughEnvCfg(BeatlesArmFlatEnvCfg):
    """Arm walk @ h=0.40 on ROUGH terrains with terrain-level curriculum.

    Rewards match arm-flat walk (includes leg L/R mirror).
    """

    def __post_init__(self):
        # Parent sets arm robot + plane; replace terrain with ROUGH + curriculum.
        super().__post_init__()
        _configure_arm_rough_terrain(self, for_play=False)


@configclass
class BeatlesArmRoughEnvCfg_PLAY(BeatlesArmFlatEnvCfg_PLAY):
    """Play on full ROUGH mix: flat / slopes / upright stairs / inv stairs / wave / rough."""

    def __post_init__(self):
        super().__post_init__()
        _configure_arm_rough_terrain(self, for_play=True)
        # 20 envs → one column type each (env ~10 is upright pyramid_stairs).
        self.scene.num_envs = 20
        self.episode_length_s = 40.0
        # Play: fixed forward 1 m/s (within ±1 training range).
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)


@configclass
class BeatlesArmRoughStairsDownEnvCfg_PLAY(BeatlesArmFlatEnvCfg_PLAY):
    """Play only on inverted pyramid stairs (下台阶), difficulty varies by row."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = _STAIRS_DOWN_PLAY_CFG
        self.scene.terrain.max_init_terrain_level = None  # sample all difficulty rows
        self.curriculum.terrain_levels = None
        self.scene.num_envs = 16
        self.episode_length_s = 40.0
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
