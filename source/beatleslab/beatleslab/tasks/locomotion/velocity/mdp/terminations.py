"""Termination terms for locomotion / stand-track recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as isaac_mdp
from isaaclab.managers import SceneEntityCfg

from .rewards import skill_mask
from .skills import LOCOMOTION, RECOVERY

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def illegal_contact_if_locomotion(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    skill_command_name: str,
) -> torch.Tensor:
    """Terminate only when base contact happens during locomotion skill."""
    contact = isaac_mdp.illegal_contact(env, threshold, sensor_cfg)
    locomotion = skill_mask(env, skill_command_name, LOCOMOTION) > 0.0
    return contact & locomotion


def recovery_idle_ground_contact(
    env: ManagerBasedRLEnv,
    skill_command_name: str,
    skill_id: int = RECOVERY,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=["base_link"]),
    threshold: float = 1.0,
    max_contact_time_s: float = 10.0,
) -> torch.Tensor:
    """Paper: terminate if ground contact persists >10s (anti-idle lying).

    Continuous ``base_link`` contact while in recovery accumulates time; breaking
    contact resets the timer. Fires as a real termination (not timeout) so Table II
    Termin. weights (-200 / -100 / -500) apply via ``is_terminated``.
    """
    n = env.scene.num_envs
    device = env.device
    buf = getattr(env, "_recovery_ground_contact_time", None)
    if buf is None or buf.shape[0] != n:
        buf = torch.zeros(n, device=device)
        env._recovery_ground_contact_time = buf

    recovery = skill_mask(env, skill_command_name, skill_id) > 0.0
    contact = isaac_mdp.illegal_contact(env, threshold, sensor_cfg)
    active = recovery & contact
    buf[:] = torch.where(active, buf + env.step_dt, torch.zeros_like(buf))
    return recovery & (buf >= float(max_contact_time_s))
