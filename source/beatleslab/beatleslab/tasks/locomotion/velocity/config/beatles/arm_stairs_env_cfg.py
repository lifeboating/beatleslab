# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Arm wheeled-leg stair-climbing env (N3PO / tita-style terrain + height scan).

Existing Flat / Rough / StandTrack PPO tasks are unchanged. This file only adds
stairs-focused configs used by the N3PO training path.
"""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import beatleslab.tasks.locomotion.velocity.mdp as mdp

from .arm_flat_env_cfg import BeatlesArmFlatEnvCfg, BeatlesArmFlatEnvCfg_PLAY

# Cost contact threshold from tita; height targets are Beatles arm walk (h≈0.40).
_TITA_MAX_CONTACT_FORCE = 500.0
_ARM_BASE_HEIGHT_TARGET = 0.40
# Isaac height_scan: (sensor_z - hit_z - offset); use nominal walk height so flat≈0.
_ARM_HEIGHT_SCAN_OFFSET = 0.40

# Tita-style wide tread for wheels (~0.61 m). Step height curriculum 2–10 cm.
STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        # First half columns ~ up, second half ~ down (curriculum assigns by col).
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.02, 0.10),
            step_width=0.61,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.02, 0.10),
            step_width=0.61,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)

# 17 x 11 = 187 points (matches tita n_scan).
_HEIGHT_SCAN_SIZE = (1.6, 1.0)
_HEIGHT_SCAN_RES = 0.1


def _apply_tita_constraint_rewards(env_cfg) -> None:
    """Copy ``tita_constraint_config.rewards.scales`` onto Arm-Stairs.

    Non-zero: tracking, termination, powers, orientation, base_height, ang_vel_xy,
    dof_acc, action_rate, collision, plus Beatles ``joint_deviation_arms`` (tita has
    no arm). Drop other beatles-only extras and terms that tita moved into NP3O costs.
    """
    r = env_cfg.rewards
    r.track_lin_vel_xy_exp.weight = 1.0
    r.track_ang_vel_z_exp.weight = 0.5
    r.termination_penalty.weight = -200.0
    r.lin_vel_z_l2.weight = 0.0
    r.ang_vel_xy_l2.weight = -0.05
    r.dof_acc_l2.weight = -2.5e-7
    r.action_rate_l2.weight = -0.01
    r.flat_orientation_l2.weight = -1.0
    # collision ↔ undesired_contacts (tita threshold 0.1 on penalised bodies)
    r.undesired_contacts.weight = -1.0
    r.undesired_contacts.params["threshold"] = 0.1
    # powers replaces flat ``energy`` (|tau*qd|); tita uses sum(tau*qd) @ -2e-5
    r.energy = None
    r.powers = RewTerm(func=mdp.powers, weight=-2e-5)
    # terrain-relative height (tita formula; Beatles walk height 0.40)
    r.base_height = RewTerm(
        func=mdp.base_height_l2_from_height_scan,
        weight=-1.0,
        params={
            "target_height": _ARM_BASE_HEIGHT_TARGET,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # In tita these are costs (or scale 0), not reward terms.
    r.dof_pos_limits = None
    # Keep arm pose hold — tita has no arm; Beatles must not swing the arm on stairs.
    # (Weight matches arm_flat shared rewards.)
    if hasattr(r, "joint_deviation_arms") and r.joint_deviation_arms is not None:
        r.joint_deviation_arms.weight = -0.1
    # Other beatles walk extras — not in tita constraint scales.
    for name in (
        "joint_deviation_legs",
        "leg_joint_vel",
        "leg_mirror_symmetry",
        "wheel_vel_symmetry",
    ):
        if hasattr(r, name):
            setattr(r, name, None)


def _configure_arm_stairs(env_cfg, *, for_play: bool = False) -> None:
    """Stairs-only generator + height scanner + tita constraint reward/cost scales."""
    terrain_gen_cfg = STAIRS_TERRAINS_CFG.replace(
        curriculum=True,
        num_rows=5 if for_play else 10,
        num_cols=20 if for_play else 20,
    )
    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = terrain_gen_cfg
    env_cfg.scene.terrain.max_init_terrain_level = None if for_play else 0

    # Height scanner on base_link (wheeled_arm USD).
    env_cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=_HEIGHT_SCAN_RES, size=_HEIGHT_SCAN_SIZE),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Expose height scan in policy group so play/debug can see it; N3PO adapter
    # also reads the sensor directly when assembling [prop|scan|priv|hist].
    env_cfg.observations.policy.height_scan = ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": _ARM_HEIGHT_SCAN_OFFSET},
        clip=(-1.0, 1.0),
        noise=Unoise(n_min=-0.02, n_max=0.02),
    )
    env_cfg.observations.critic.height_scan = ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": _ARM_HEIGHT_SCAN_OFFSET},
        clip=(-1.0, 1.0),
    )

    # Stash for N3PO adapter obs (must match policy height_scan offset).
    env_cfg.n3po_height_scan_offset = _ARM_HEIGHT_SCAN_OFFSET

    if for_play:
        env_cfg.curriculum.terrain_levels = None
        env_cfg.observations.policy.enable_corruption = False
    else:
        env_cfg.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

    _apply_tita_constraint_rewards(env_cfg)

    # tita command ranges
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

    # Keep height scanner in sync with control rate.
    if env_cfg.scene.height_scanner is not None:
        env_cfg.scene.height_scanner.update_period = env_cfg.decimation * env_cfg.sim.dt

    # Stash for N3PO adapter (feet_contact_forces threshold).
    env_cfg.n3po_max_contact_force = _TITA_MAX_CONTACT_FORCE


@configclass
class BeatlesArmStairsEnvCfg(BeatlesArmFlatEnvCfg):
    """Arm walk on wide pyramid stairs with height scan (for N3PO training)."""

    def __post_init__(self):
        super().__post_init__()
        _configure_arm_stairs(self, for_play=False)
        # Slightly longer episodes for stair traversal.
        self.episode_length_s = 20.0


@configclass
class BeatlesArmStairsEnvCfg_PLAY(BeatlesArmFlatEnvCfg_PLAY):
    """Play / eval on stairs-only terrain with height scan."""

    def __post_init__(self):
        super().__post_init__()
        _configure_arm_stairs(self, for_play=True)
        self.scene.num_envs = 16
        self.episode_length_s = 40.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
