from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as isaac_mdp
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

from .recovery_poses import (
    FLAT_BELLY_BACK_LEG_JOINT_POS,
    FLAT_BELLY_SAFE_LEG_JOINT_POS,
    RECOVERY_CROUCH_JOINT_POS,
    RECOVERY_HEAD_DOWN_LEGS_UP_JOINT_POS,
    RECOVERY_SUPINE_LEGS_UP_JOINT_POS,
)

_LEG_JOINT_NAMES_DEFAULT = ("HipR", "KneeR", "HipL", "KneeL")
# Bodies that must stay above the ground for flat-belly random-leg spawns.
_FLAT_BELLY_CLEAR_BODIES = (
    "left_hip_link",
    "right_hip_link",
    "left_knee_link",
    "right_knee_link",
    "left_wheel_link",
    "right_wheel_link",
)
# USD soft limits are wrongly ±π for all legs; use URDF-correct signed ranges.
# At pitch=0, FK-safe (no knee-prop) clusters into two modes:
#   FRONT: HipR≈-π folds thighs over the nose; knees/wheels stay above belly.
#   BACK:  HipR≈0 + large Knee folds shanks behind the tail (wheels near ground).
# Mid hips (e.g. -2.5…-0.2) plant knees under the chassis — rejected by the filter.
_FLAT_BELLY_LEG_SAMPLE_RANGE_FRONT = {
    "HipR": (-2.83, -2.70),
    "KneeR": (0.30, 2.10),
    "HipL": (2.70, 2.83),
    "KneeL": (-2.10, -0.30),
}
_FLAT_BELLY_LEG_SAMPLE_RANGE_BACK = {
    "HipR": (-0.05, 0.0),
    "KneeR": (2.55, 2.80),
    "HipL": (0.0, 0.05),
    "KneeL": (-2.80, -2.55),
}
# Default alias (front) kept for callers that pass a single range override.
_FLAT_BELLY_LEG_SAMPLE_RANGE = _FLAT_BELLY_LEG_SAMPLE_RANGE_FRONT
from .skills import LOCOMOTION


def _reset_recovery_root_uniform(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    *,
    belly_down_only: bool,
    asset: Articulation,
) -> None:
    pr = pose_range
    range_list = [pr.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device
    )
    pitch_lo, pitch_hi = pr.get("pitch", (0.0, 0.0))
    if not belly_down_only and pitch_hi > 0.6:
        pitch_sign = torch.where(
            torch.rand(len(env_ids), device=asset.device) > 0.5,
            torch.ones(len(env_ids), device=asset.device),
            -torch.ones(len(env_ids), device=asset.device),
        )
        rand_samples[:, 4] = rand_samples[:, 4].abs() * pitch_sign
    elif belly_down_only and pitch_lo >= 0.0:
        rand_samples[:, 4] = rand_samples[:, 4].abs()

    positions = env.scene.env_origins[env_ids] + rand_samples[:, 0:3]
    orientations = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    vr = velocity_range
    vel_range_list = [vr.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    vel_ranges = torch.tensor(vel_range_list, device=asset.device)
    vel_samples = math_utils.sample_uniform(
        vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=asset.device
    )
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(vel_samples, env_ids=env_ids)


def _reset_recovery_joints_by_pitch(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    *,
    recovery_joint_position_noise: float,
    recovery_brace_joint_pos_head_down: dict[str, float] | None,
    recovery_brace_joint_pos_supine: dict[str, float] | None,
    force_head_down: bool = False,
    asset: Articulation,
    asset_cfg: SceneEntityCfg,
) -> None:
    head_down_pose = recovery_brace_joint_pos_head_down or RECOVERY_HEAD_DOWN_LEGS_UP_JOINT_POS
    supine_pose = recovery_brace_joint_pos_supine or RECOVERY_SUPINE_LEGS_UP_JOINT_POS

    if force_head_down:
        reset_recovery_joints_brace(
            env,
            env_ids,
            brace_joint_pos=head_down_pose,
            position_noise=recovery_joint_position_noise,
            asset_cfg=asset_cfg,
        )
        return

    _, pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w[env_ids])
    head_down_ids = env_ids[pitch > 0.5]
    supine_ids = env_ids[pitch < -0.5]

    if len(head_down_ids) > 0:
        reset_recovery_joints_brace(
            env,
            head_down_ids,
            brace_joint_pos=head_down_pose,
            position_noise=recovery_joint_position_noise,
            asset_cfg=asset_cfg,
        )
    if len(supine_ids) > 0:
        reset_recovery_joints_brace(
            env,
            supine_ids,
            brace_joint_pos=supine_pose,
            position_noise=recovery_joint_position_noise,
            asset_cfg=asset_cfg,
        )


def reset_recovery_joints_brace(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    brace_joint_pos: dict[str, float],
    position_noise: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    *,
    start_from_current: bool = False,
):
    """Initialize recovery episodes with brace joint targets.

    Args:
        start_from_current: If True, keep already-written joints (e.g. random legs)
            and only overwrite keys in ``brace_joint_pos``. Needed when arm tuck is
            applied after ``reset_recovery_joints_random`` — otherwise default stand
            leg angles wipe the random sample and poke through the floor on belly spawn.
    """
    if len(env_ids) == 0:
        return
    asset: Articulation = env.scene[asset_cfg.name]
    if start_from_current:
        joint_pos = asset.data.joint_pos[env_ids].clone()
    else:
        joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = torch.zeros_like(joint_pos)

    for joint_name, target_pos in brace_joint_pos.items():
        joint_ids = asset.find_joints(joint_name)[0]
        noise = math_utils.sample_uniform(
            -position_noise, position_noise, (len(env_ids), len(joint_ids)), joint_pos.device
        )
        joint_pos[:, joint_ids] = target_pos + noise

    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def reset_recovery_joints_random(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    joint_names: tuple[str, ...] | list[str] = _LEG_JOINT_NAMES_DEFAULT,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Belly-down baseline: sample Hip/Knee uniformly in soft joint limits."""
    if len(env_ids) == 0:
        return
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = torch.zeros_like(joint_pos)
    limits = asset.data.soft_joint_pos_limits[env_ids]
    for joint_name in joint_names:
        joint_ids = asset.find_joints(joint_name)[0]
        lo = limits[:, joint_ids, 0]
        hi = limits[:, joint_ids, 1]
        joint_pos[:, joint_ids] = math_utils.sample_uniform(lo, hi, lo.shape, device=asset.device)
    joint_pos = joint_pos.clamp_(limits[..., 0], limits[..., 1])
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def reset_recovery_joints_random_clear_ground(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    joint_names: tuple[str, ...] | list[str] = _LEG_JOINT_NAMES_DEFAULT,
    body_names: tuple[str, ...] | list[str] = _FLAT_BELLY_CLEAR_BODIES,
    min_clearance: float = 0.04,
    max_tries: int = 64,
    fallback_joint_pos: dict[str, float] | None = None,
    sample_ranges: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Sample Hip/Knee for pitch=0 belly-flat spawn (FK-safe at t=0 only).

    Mixes FRONT-folded and BACK-folded modes so legs are not always on the nose.
    Accept if knees stay above the chassis, or wheels rest near the ground while
    knees remain at/above the belly (no knee-prop). After reset, joints are not
    held kinematically — they may fall under gravity / soft PD.
    """
    if len(env_ids) == 0:
        return
    asset: Articulation = env.scene[asset_cfg.name]
    device = asset.device
    fallback = dict(fallback_joint_pos or FLAT_BELLY_SAFE_LEG_JOINT_POS)
    # Optional single-range override; otherwise alternate FRONT / BACK modes.
    force_ranges = dict(sample_ranges) if sample_ranges is not None else None

    body_name_list = list(asset.data.body_names)
    if "base_link" not in body_name_list:
        reset_recovery_joints_random(env, env_ids, joint_names=joint_names, asset_cfg=asset_cfg)
        return
    base_id = body_name_list.index("base_link")
    knee_names = ("left_knee_link", "right_knee_link")
    wheel_names = ("left_wheel_link", "right_wheel_link")
    knee_ids = [body_name_list.index(n) for n in knee_names if n in body_name_list]
    wheel_ids = [body_name_list.index(n) for n in wheel_names if n in body_name_list]
    if not knee_ids or not wheel_ids:
        reset_recovery_joints_random(env, env_ids, joint_names=joint_names, asset_cfg=asset_cfg)
        return
    knee_ids_t = torch.tensor(knee_ids, device=device, dtype=torch.long)
    wheel_ids_t = torch.tensor(wheel_ids, device=device, dtype=torch.long)

    pending = env_ids.clone()
    named_jids = {n: asset.find_joints(n)[0] for n in joint_names}
    # Sticky per-env mode so retries stay in the same FRONT/BACK basin.
    mode_back = torch.rand(asset.num_instances, device=device) < 0.5

    for _ in range(int(max_tries)):
        if len(pending) == 0:
            break
        joint_pos = asset.data.default_joint_pos[pending].clone()
        joint_vel = torch.zeros_like(joint_pos)
        n_p = len(pending)
        use_back = mode_back[pending]
        for joint_name, joint_ids in named_jids.items():
            if force_ranges is not None:
                lo, hi = force_ranges.get(joint_name, (-math.pi, math.pi))
                lo_t = torch.full((n_p, len(joint_ids)), float(lo), device=device)
                hi_t = torch.full((n_p, len(joint_ids)), float(hi), device=device)
            else:
                lo_f, hi_f = _FLAT_BELLY_LEG_SAMPLE_RANGE_FRONT[joint_name]
                lo_b, hi_b = _FLAT_BELLY_LEG_SAMPLE_RANGE_BACK[joint_name]
                lo_t = torch.where(
                    use_back.unsqueeze(1),
                    torch.full((n_p, len(joint_ids)), float(lo_b), device=device),
                    torch.full((n_p, len(joint_ids)), float(lo_f), device=device),
                )
                hi_t = torch.where(
                    use_back.unsqueeze(1),
                    torch.full((n_p, len(joint_ids)), float(hi_b), device=device),
                    torch.full((n_p, len(joint_ids)), float(hi_f), device=device),
                )
            joint_pos[:, joint_ids] = math_utils.sample_uniform(lo_t, hi_t, lo_t.shape, device=device)
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=pending)
        asset.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=0.0)

        origins_z = env.scene.env_origins[pending, 2]
        base_z = asset.data.body_pos_w[pending, base_id, 2] - origins_z
        knee_z = asset.data.body_pos_w[pending][:, knee_ids_t, 2] - origins_z.unsqueeze(1)
        wheel_z = asset.data.body_pos_w[pending][:, wheel_ids_t, 2] - origins_z.unsqueeze(1)
        knee_min = knee_z.min(dim=1).values
        wheel_min = wheel_z.min(dim=1).values
        # Legs up: both knee & wheel clearly above belly.
        legs_up = (knee_min >= base_z + 0.04) & (wheel_min >= base_z + 0.04)
        # Or wheels resting on floor, knees not underground / not below belly.
        wheels_down = (
            (wheel_min >= 0.05)
            & (wheel_min <= 0.14)
            & (knee_min >= base_z - 0.01)
            & (knee_min >= 0.05)
        )
        clear = legs_up | wheels_down
        pending = pending[~clear]

    if len(pending) > 0:
        # Prefer a BACK fallback for envs that asked for back mode.
        back_pending = pending[mode_back[pending]]
        front_pending = pending[~mode_back[pending]]
        if len(front_pending) > 0:
            reset_recovery_joints_brace(
                env,
                front_pending,
                brace_joint_pos=fallback,
                position_noise=0.0,
                asset_cfg=asset_cfg,
                start_from_current=False,
            )
        if len(back_pending) > 0:
            reset_recovery_joints_brace(
                env,
                back_pending,
                brace_joint_pos=dict(FLAT_BELLY_BACK_LEG_JOINT_POS),
                position_noise=0.0,
                asset_cfg=asset_cfg,
                start_from_current=False,
            )


def reset_robot_by_skill(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    skill_command_name: str,
    locomotion_pose_range: dict[str, tuple[float, float]],
    locomotion_velocity_range: dict[str, tuple[float, float]],
    recovery_pose_range: dict[str, tuple[float, float]],
    recovery_velocity_range: dict[str, tuple[float, float]],
    locomotion_joint_position_range: tuple[float, float] = (0.95, 1.05),
    locomotion_joint_velocity_range: tuple[float, float] = (0.0, 0.0),
    recovery_joint_position_noise: float = 0.35,
    recovery_belly_down_only: bool = False,
    recovery_random_leg_joints: bool = False,
    recovery_random_legs_clear_ground: bool = False,
    recovery_fixed_leg_joint_pos: dict[str, float] | None = None,
    recovery_brace_joint_pos_head_down: dict[str, float] | None = None,
    recovery_brace_joint_pos_supine: dict[str, float] | None = None,
    recovery_plant_spawn_fraction: float = 0.0,
    recovery_plant_pose_range: dict[str, tuple[float, float]] | None = None,
    recovery_plant_joint_pos: dict[str, float] | None = None,
    recovery_plant_joint_noise: float = 0.05,
    recovery_arm_joint_pos: dict[str, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset root state and leg joints depending on the active skill.

    ``recovery_fixed_leg_joint_pos`` (curriculum): write that brace after root reset,
    skipping random / pitch-based leg sampling.
    """
    skill_term = env.command_manager.get_term(skill_command_name)
    # Reset events run before command_manager.reset(); sample skill first so spawn matches episode.
    skill_term._resample_command(env_ids)
    env._skill_resampled_on_reset_event = True
    skill_ids = skill_term.skill_id[env_ids]

    locomotion_ids = env_ids[skill_ids == LOCOMOTION]
    recovery_ids = env_ids[skill_ids != LOCOMOTION]

    if len(locomotion_ids) > 0:
        isaac_mdp.reset_root_state_uniform(
            env,
            locomotion_ids,
            pose_range=locomotion_pose_range,
            velocity_range=locomotion_velocity_range,
            asset_cfg=asset_cfg,
        )
        isaac_mdp.reset_joints_by_scale(
            env,
            locomotion_ids,
            position_range=locomotion_joint_position_range,
            velocity_range=locomotion_joint_velocity_range,
            asset_cfg=asset_cfg,
        )

    if len(recovery_ids) > 0:
        asset: Articulation = env.scene[asset_cfg.name]
        use_plant_curriculum = (
            recovery_plant_spawn_fraction > 0.0
            and recovery_plant_pose_range is not None
            and recovery_plant_joint_pos is not None
        )
        if use_plant_curriculum:
            plant_mask = torch.rand(len(recovery_ids), device=asset.device) < recovery_plant_spawn_fraction
            plant_ids = recovery_ids[plant_mask]
            belly_ids = recovery_ids[~plant_mask]
        else:
            plant_ids = recovery_ids[:0]
            belly_ids = recovery_ids

        if len(belly_ids) > 0:
            _reset_recovery_root_uniform(
                env,
                belly_ids,
                recovery_pose_range,
                recovery_velocity_range,
                belly_down_only=recovery_belly_down_only,
                asset=asset,
            )
            if recovery_fixed_leg_joint_pos is not None:
                reset_recovery_joints_brace(
                    env,
                    belly_ids,
                    brace_joint_pos=recovery_fixed_leg_joint_pos,
                    position_noise=recovery_joint_position_noise,
                    asset_cfg=asset_cfg,
                    start_from_current=False,
                )
            elif recovery_random_leg_joints:
                if recovery_random_legs_clear_ground:
                    reset_recovery_joints_random_clear_ground(env, belly_ids, asset_cfg=asset_cfg)
                else:
                    reset_recovery_joints_random(env, belly_ids, asset_cfg=asset_cfg)
            else:
                _reset_recovery_joints_by_pitch(
                    env,
                    belly_ids,
                    recovery_joint_position_noise=recovery_joint_position_noise,
                    recovery_brace_joint_pos_head_down=recovery_brace_joint_pos_head_down,
                    recovery_brace_joint_pos_supine=recovery_brace_joint_pos_supine,
                    force_head_down=recovery_belly_down_only,
                    asset=asset,
                    asset_cfg=asset_cfg,
                )
        if len(plant_ids) > 0:
            _reset_recovery_root_uniform(
                env,
                plant_ids,
                recovery_plant_pose_range,
                recovery_velocity_range,
                belly_down_only=True,
                asset=asset,
            )
            reset_recovery_joints_brace(
                env,
                plant_ids,
                brace_joint_pos=recovery_plant_joint_pos,
                position_noise=recovery_plant_joint_noise,
                asset_cfg=asset_cfg,
            )
        if recovery_arm_joint_pos is not None:
            # Preserve legs already set (random / plant / pitch brace); only tuck arms.
            reset_recovery_joints_brace(
                env,
                recovery_ids,
                brace_joint_pos=recovery_arm_joint_pos,
                position_noise=0.0,
                asset_cfg=asset_cfg,
                start_from_current=True,
            )
        # Flat-belly / fixed-leg: action offset baseline = spawn pose so action=0
        # does not yank legs from folded → crouch stand (that slam tips the belly).
        if recovery_random_legs_clear_ground or recovery_fixed_leg_joint_pos is not None:
            _sync_default_joint_pos_to_current(asset, recovery_ids)
        _cache_recovery_spawn_state(env, recovery_ids, asset)
        _reset_recovery_episode_flags(env, recovery_ids)


def _sync_default_joint_pos_to_current(asset: Articulation, env_ids: torch.Tensor) -> None:
    """Point PD / joint_pos_rel defaults at the just-written spawn joints."""
    if len(env_ids) == 0:
        return
    q = asset.data.joint_pos[env_ids].clone()
    asset.data.default_joint_pos[env_ids] = q
    asset.set_joint_position_target(q, env_ids=env_ids)


def _reset_recovery_episode_flags(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Clear recovery episode timers on reset."""
    if len(env_ids) == 0:
        return
    device = env.device
    n = env.scene.num_envs
    if not hasattr(env, "_recovery_ground_contact_time") or env._recovery_ground_contact_time.shape[0] != n:
        env._recovery_ground_contact_time = torch.zeros(n, device=device)
    else:
        env._recovery_ground_contact_time[env_ids] = 0.0


def _cache_recovery_spawn_state(env: ManagerBasedEnv, env_ids: torch.Tensor, asset: Articulation) -> None:
    """Store post-reset root/joint state so play settle can re-apply before physics flips the pose."""
    if len(env_ids) == 0:
        return
    if not hasattr(env, "_recovery_spawn_root_pose"):
        env._recovery_spawn_root_pose = torch.zeros(env.scene.num_envs, 7, device=asset.device)
        env._recovery_spawn_joint_pos = asset.data.joint_pos.clone()
        env._recovery_spawn_valid = torch.zeros(env.scene.num_envs, dtype=torch.bool, device=asset.device)
    root_pose = torch.cat([asset.data.root_pos_w[env_ids], asset.data.root_quat_w[env_ids]], dim=-1)
    env._recovery_spawn_root_pose[env_ids] = root_pose
    env._recovery_spawn_joint_pos[env_ids] = asset.data.joint_pos[env_ids].clone()
    env._recovery_spawn_valid[env_ids] = True


def apply_recovery_spawn_settle(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    skill_command_name: str,
    skill_id: int,
    settle_steps: int = 15,
    reapply_pose: bool = True,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Zero velocity and optionally re-apply cached spawn pose after recovery reset."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    skill_term = env.command_manager.get_term(skill_command_name)
    recovery_mask = skill_term.skill_id[env_ids] == skill_id
    early_mask = env.episode_length_buf[env_ids] < settle_steps
    active_ids = env_ids[recovery_mask & early_mask]
    if len(active_ids) == 0:
        return

    if (
        reapply_pose
        and hasattr(env, "_recovery_spawn_valid")
        and hasattr(env, "_recovery_spawn_root_pose")
    ):
        valid = env._recovery_spawn_valid[active_ids]
        if valid.any():
            valid_ids = active_ids[valid]
            asset.write_root_pose_to_sim(env._recovery_spawn_root_pose[valid_ids], env_ids=valid_ids)
            asset.write_joint_state_to_sim(
                env._recovery_spawn_joint_pos[valid_ids],
                torch.zeros_like(env._recovery_spawn_joint_pos[valid_ids]),
                env_ids=valid_ids,
            )

    vel = torch.zeros(len(active_ids), 6, device=asset.device)
    asset.write_root_velocity_to_sim(vel, env_ids=active_ids)

