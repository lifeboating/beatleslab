"""Locomotion / stand-track recovery reward helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as isaac_mdp
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _finite_reward(reward: torch.Tensor, *, max_abs: float = 50.0) -> torch.Tensor:
    """Replace NaN/Inf and clamp huge finite values (prevents action_rate blow-ups)."""
    return torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0).clamp(-max_abs, max_abs)


def _height_phase_gate(
    env: ManagerBasedRLEnv,
    min_height: float,
    full_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Soft stage-2 gate: 0 below ``min_height``, 1 at/above ``full_height``."""
    asset = env.scene[asset_cfg.name]
    h = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    denom = max(float(full_height) - float(min_height), 1e-3)
    return torch.clamp((h - float(min_height)) / denom, min=0.0, max=1.0)


def skill_mask(env: ManagerBasedRLEnv, skill_command_name: str, skill_id: int) -> torch.Tensor:
    """Return a per-environment mask for the requested skill."""
    skill_term = env.command_manager.get_term(skill_command_name)
    return (skill_term.skill_id == skill_id).float()


def skill_indicator(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return the one-hot skill indicator from the command manager."""
    return env.command_manager.get_command(command_name)


def track_lin_vel_xy_exp_gated(
    env: ManagerBasedRLEnv, command_name: str, skill_command_name: str, skill_id: int, std: float
) -> torch.Tensor:
    reward = isaac_mdp.track_lin_vel_xy_exp(env, std, command_name)
    return reward * skill_mask(env, skill_command_name, skill_id)


def track_ang_vel_z_exp_gated(
    env: ManagerBasedRLEnv, command_name: str, skill_command_name: str, skill_id: int, std: float
) -> torch.Tensor:
    reward = isaac_mdp.track_ang_vel_z_exp(env, std, command_name)
    return reward * skill_mask(env, skill_command_name, skill_id)


def action_rate_l2_gated(
    env: ManagerBasedRLEnv, skill_command_name: str, skill_id: int
) -> torch.Tensor:
    action = torch.nan_to_num(env.action_manager.action, nan=0.0, posinf=0.0, neginf=0.0)
    prev_action = torch.nan_to_num(env.action_manager.prev_action, nan=0.0, posinf=0.0, neginf=0.0)
    reward = torch.sum(torch.square(action - prev_action), dim=1)
    return _finite_reward(reward * skill_mask(env, skill_command_name, skill_id))


def energy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    torque = torch.nan_to_num(asset.data.applied_torque, nan=0.0, posinf=0.0, neginf=0.0)
    vel = torch.nan_to_num(asset.data.joint_vel, nan=0.0, posinf=0.0, neginf=0.0)
    return _finite_reward(torch.norm(torch.abs(torque * vel), dim=-1))


def powers(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Tita-style mechanical power: sum(tau * qd). Used by Arm-Stairs N3PO rewards."""
    asset = env.scene[asset_cfg.name]
    torque = torch.nan_to_num(asset.data.applied_torque, nan=0.0, posinf=0.0, neginf=0.0)
    vel = torch.nan_to_num(asset.data.joint_vel, nan=0.0, posinf=0.0, neginf=0.0)
    return _finite_reward(torch.sum(torque * vel, dim=-1))


def energy_gated(
    env: ManagerBasedRLEnv, skill_command_name: str, skill_id: int, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    return energy(env, asset_cfg) * skill_mask(env, skill_command_name, skill_id)


def base_height_l2_from_height_scan(
    env: ManagerBasedRLEnv,
    target_height: float,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Tita-style base height: (mean(root_z - terrain_hits) - target)^2."""
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    hits_z = torch.nan_to_num(sensor.data.ray_hits_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    terrain_z = torch.mean(hits_z, dim=-1)
    base_height = asset.data.root_pos_w[:, 2] - terrain_z
    return torch.square(base_height - target_height)


def flat_orientation_l2_gated(
    env: ManagerBasedRLEnv, skill_command_name: str, skill_id: int
) -> torch.Tensor:
    return isaac_mdp.flat_orientation_l2(env) * skill_mask(env, skill_command_name, skill_id)


def dof_acc_l2_gated(
    env: ManagerBasedRLEnv, skill_command_name: str, skill_id: int
) -> torch.Tensor:
    return isaac_mdp.joint_acc_l2(env) * skill_mask(env, skill_command_name, skill_id)


def joint_deviation_l1_gated(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return isaac_mdp.joint_deviation_l1(env, asset_cfg) * skill_mask(env, skill_command_name, skill_id)


def joint_vel_l2_gated(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return isaac_mdp.joint_vel_l2(env, asset_cfg) * skill_mask(env, skill_command_name, skill_id)


def base_height_l2_relative(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base height above local ground using L2 squared kernel."""
    asset = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.square(height - target_height)


def base_height_l2_relative_gated(
    env: ManagerBasedRLEnv,
    target_height: float,
    skill_command_name: str,
    skill_id: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return base_height_l2_relative(env, target_height, asset_cfg) * skill_mask(
        env, skill_command_name, skill_id
    )


def leg_mirror_symmetry_l2(
    env: ManagerBasedRLEnv,
    right_joint_names: list[str],
    left_joint_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize left-right leg asymmetry for mirrored hip/knee joints (right + left -> 0)."""
    asset = env.scene[asset_cfg.name]
    right_ids = asset.find_joints(right_joint_names, preserve_order=True)[0]
    left_ids = asset.find_joints(left_joint_names, preserve_order=True)[0]
    right_pos = torch.nan_to_num(asset.data.joint_pos[:, right_ids], nan=0.0, posinf=0.0, neginf=0.0)
    left_pos = torch.nan_to_num(asset.data.joint_pos[:, left_ids], nan=0.0, posinf=0.0, neginf=0.0)
    return _finite_reward(torch.sum(torch.square(right_pos + left_pos), dim=1))


def leg_mirror_symmetry_l2_gated(
    env: ManagerBasedRLEnv,
    right_joint_names: list[str],
    left_joint_names: list[str],
    skill_command_name: str,
    skill_id: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    stage2_min_height: float | None = None,
    stage2_full_height: float | None = None,
) -> torch.Tensor:
    """Skill-gated mirror penalty; optional height stage-2 gate (StandTrack)."""
    raw = leg_mirror_symmetry_l2(env, right_joint_names, left_joint_names, asset_cfg)
    out = raw * skill_mask(env, skill_command_name, skill_id)
    if stage2_min_height is not None and stage2_full_height is not None:
        out = out * _height_phase_gate(env, stage2_min_height, stage2_full_height, asset_cfg)
    return out


def wheel_vel_symmetry_l2(
    env: ManagerBasedRLEnv,
    right_wheel_name: str,
    left_wheel_name: str,
    command_name: str = "base_velocity",
    ang_vel_threshold: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize left-right wheel speed mismatch when driving mostly straight."""
    asset = env.scene[asset_cfg.name]
    right_id = asset.find_joints(right_wheel_name)[0][0]
    left_id = asset.find_joints(left_wheel_name)[0][0]
    diff = asset.data.joint_vel[:, right_id] - asset.data.joint_vel[:, left_id]
    reward = torch.square(diff)
    ang_cmd = torch.abs(env.command_manager.get_command(command_name)[:, 2])
    return reward * (ang_cmd < ang_vel_threshold).float()


def wheel_vel_symmetry_l2_gated(
    env: ManagerBasedRLEnv,
    command_name: str,
    right_wheel_name: str,
    left_wheel_name: str,
    skill_command_name: str,
    skill_id: int,
    ang_vel_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return wheel_vel_symmetry_l2(
        env, right_wheel_name, left_wheel_name, command_name, ang_vel_threshold, asset_cfg
    ) * skill_mask(env, skill_command_name, skill_id)








def recovery_track_stand_joint_exp(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    target_joint_pos: dict[str, float],
    std: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Douyin-style baseline: reward tracking a fixed stand joint pose."""
    asset = env.scene[asset_cfg.name]
    n = env.scene.num_envs
    device = env.device
    errs = []
    for name, target in target_joint_pos.items():
        jids = asset.find_joints(name)[0]
        q = asset.data.joint_pos[:, jids]
        t = torch.full((n, len(jids)), float(target), device=device)
        errs.append(torch.mean(torch.square(q - t), dim=1))
    mse = torch.stack(errs, dim=-1).mean(dim=-1)
    raw = torch.exp(-mse / (float(std) ** 2))
    return _finite_reward(raw * skill_mask(env, skill_command_name, skill_id))



def recovery_track_height_exp(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    target_height: float = 0.40,
    std: float = 0.12,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Soft height tracking toward target root height (no attitude gate)."""
    asset = env.scene[asset_cfg.name]
    h = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    err = h - float(target_height)
    raw = torch.exp(-torch.square(err) / (float(std) ** 2))
    return _finite_reward(raw * skill_mask(env, skill_command_name, skill_id))


def recovery_stand_ang_vel_z_l2(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    min_height: float = 0.28,
    target_height: float = 0.40,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize yaw rate after the chassis has mostly stood up.

    ``raw = ω_z² · clamp((h − h_min) / (h_tgt − h_min), 0, 1)`` so get-up twist
    is lightly gated and in-place spinning after stand is discouraged.
    """
    asset = env.scene[asset_cfg.name]
    h = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    denom = max(float(target_height) - float(min_height), 1e-3)
    stand_gate = torch.clamp((h - float(min_height)) / denom, min=0.0, max=1.0)
    wz2 = torch.square(torch.nan_to_num(asset.data.root_ang_vel_b[:, 2], nan=0.0))
    return _finite_reward(wz2 * stand_gate * skill_mask(env, skill_command_name, skill_id))


def recovery_stand_ang_vel_xy_l2(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    stage2_min_height: float = 0.30,
    stage2_full_height: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize pitch/roll rate after stand (stage-2 height gate).

    ``raw = (ω_x² + ω_y²) · height_gate`` — damps nodding without blocking get-up.
    """
    asset = env.scene[asset_cfg.name]
    wxy2 = torch.sum(torch.square(torch.nan_to_num(asset.data.root_ang_vel_b[:, :2], nan=0.0)), dim=-1)
    gate = _height_phase_gate(env, stage2_min_height, stage2_full_height, asset_cfg)
    return _finite_reward(wxy2 * gate * skill_mask(env, skill_command_name, skill_id))


def recovery_wheel_load_exp(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int,
    sensor_cfg: SceneEntityCfg,
    robot_weight_n: float = 75.0,
    scale: float = 8.3,
    per_wheel: bool = False,
    stage2_min_height: float | None = None,
    stage2_full_height: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward wheel normal force near robot weight (wheels carry the chassis).

    - ``per_wheel=False`` (default): ``exp(-scale * ((ΣF − W) / W)²)`` — sum only.
    - ``per_wheel=True``: each wheel targets ``W/2``, then ``√(r_R · r_L)``.
      One unloaded wheel kills the score (stops single-wheel stomping farm).
    - Optional ``stage2_*`` height gate: term is off while low, full after stand-up.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    fz = torch.abs(torch.nan_to_num(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2], nan=0.0))
    m = max(float(robot_weight_n), 1e-3)
    if per_wheel:
        # Expect exactly two wheel bodies in sensor_cfg; reward geometric mean.
        half = 0.5 * m
        per = torch.exp(-float(scale) * torch.square((fz - half) / half))
        raw = torch.sqrt(torch.clamp(per[:, 0] * per[:, 1], min=0.0))
    else:
        wheel_fz = torch.sum(fz, dim=-1)
        raw = torch.exp(-float(scale) * torch.square((wheel_fz - m) / m))
    out = raw * skill_mask(env, skill_command_name, skill_id)
    if stage2_min_height is not None and stage2_full_height is not None:
        out = out * _height_phase_gate(env, stage2_min_height, stage2_full_height, asset_cfg)
    return _finite_reward(out)


