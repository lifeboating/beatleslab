"""Isaac Lab → tita-style VecEnv adapter for N3PO stairs training.

Builds observation layout expected by ``ActorCriticBarlowTwins``:

    [ proprio | height_scan | priv_latent | history * proprio ]

and returns per-step costs for NP3O. Existing PPO train/play paths are untouched.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import ContactSensor, RayCaster


class N3POStairsVecEnv:
    """Minimal VecEnv surface consumed by ``OnConstraintPolicyRunner``."""

    # Must match ActorCriticBarlowTwins / tita layout choices.
    N_SCAN = 187
    N_PRIV = 29
    HISTORY_LEN = 10
    NUM_COSTS = 6
    # proprio: ang(3)+grav(3)+cmd(3)+q(12)+qd(12)+a(6) = 39
    N_PROPRIO = 39
    NUM_ACTIONS = 6

    def __init__(self, env: ManagerBasedRLEnv, device: str | torch.device | None = None):
        self.env = env
        self.unwrapped: ManagerBasedRLEnv = env.unwrapped if hasattr(env, "unwrapped") else env
        self.device = torch.device(device or self.unwrapped.device)
        self.num_envs = self.unwrapped.num_envs
        self.max_episode_length = int(self.unwrapped.max_episode_length)
        self.episode_length_buf = self.unwrapped.episode_length_buf

        self.num_actions = self.NUM_ACTIONS
        self.num_obs = self.N_PROPRIO + self.N_SCAN + self.HISTORY_LEN * self.N_PROPRIO + self.N_PRIV
        self.num_privileged_obs = self.num_obs  # same buffer for critic in this port

        # Fake cfg tree expected by OnConstraintPolicyRunner.
        self.cfg = SimpleNamespace(
            env=SimpleNamespace(
                n_proprio=self.N_PROPRIO,
                n_scan=self.N_SCAN,
                n_priv_latent=self.N_PRIV,
                history_len=self.HISTORY_LEN,
            ),
            cost=SimpleNamespace(num_costs=self.NUM_COSTS),
        )

        # Cost scales (k) and thresholds (d) — exact mirror of tita_constraint_config.costs.
        # Order: pos_limit, torque_limit, dof_vel_limits, acc_smoothness,
        #        feet_contact_forces, stumble
        self.cost_k_values = torch.tensor(
            [[0.3, 0.3, 0.3, 0.1, 0.1, 0.1]], device=self.device, dtype=torch.float32
        )
        self.cost_d_values_tensor = torch.zeros(1, 1, self.NUM_COSTS, device=self.device)
        # tita LeggedRobotCfg.rewards.max_contact_force; height offset is Beatles h≈0.40
        cfg_root = getattr(self.unwrapped, "cfg", None)
        self.max_contact_force = float(getattr(cfg_root, "n3po_max_contact_force", 500.0))
        self.height_scan_offset = float(getattr(cfg_root, "n3po_height_scan_offset", 0.40))
        # tita soft_torque_limit / soft_dof_vel_limit default to 1.0
        self.soft_torque_limit = 1.0
        self.soft_dof_vel_limit = 1.0
        self.soft_dof_pos_limit = 0.9  # tita_constraint_config.rewards.soft_dof_pos_limit

        self._proprio_hist = torch.zeros(
            self.num_envs, self.HISTORY_LEN, self.N_PROPRIO, device=self.device
        )
        self._last_dof_vel: torch.Tensor | None = None
        self._last_action = torch.zeros(self.num_envs, self.NUM_ACTIONS, device=self.device)
        self.depth_buffer = None  # camera off

        robot: Articulation = self.unwrapped.scene["robot"]
        # Resolve wheel / base body ids for costs (best-effort by name).
        names = list(robot.data.body_names)
        self._wheel_ids = [i for i, n in enumerate(names) if "wheel" in n.lower()]
        self._base_ids = [i for i, n in enumerate(names) if n in ("base_link", "base")]
        if not self._wheel_ids:
            self._wheel_ids = list(range(min(2, len(names))))
        if not self._base_ids:
            self._base_ids = [0]

    # ------------------------------------------------------------------
    # Public API used by OnConstraintPolicyRunner
    # ------------------------------------------------------------------
    def reset(self):
        obs_dict, _ = self.unwrapped.reset()
        self._sync_episode_length()
        self._last_action.zero_()
        self._last_dof_vel = self.unwrapped.scene["robot"].data.joint_vel.clone()
        proprio = self._build_proprio()
        self._proprio_hist.zero_()
        self._proprio_hist[:, -1] = proprio
        obs = self._assemble_obs(proprio)
        self._obs_buf = obs
        self._critic_obs_buf = obs.clone()
        return obs

    def get_observations(self) -> torch.Tensor:
        return self._obs_buf

    def get_privileged_observations(self) -> torch.Tensor:
        return self._critic_obs_buf

    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device)
        # Clip to env action dim if wrapper expects it.
        obs_dict, rew, terminated, truncated, extras = self.unwrapped.step(actions)
        dones = (terminated | truncated).to(dtype=torch.float32)
        self._last_action = actions[:, : self.NUM_ACTIONS].clone()
        self._sync_episode_length()

        proprio = self._build_proprio()
        # Shift history; on done reset that env's history then write current.
        self._proprio_hist[:, :-1] = self._proprio_hist[:, 1:].clone()
        self._proprio_hist[:, -1] = proprio
        done_ids = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self._proprio_hist[done_ids] = 0.0
            self._proprio_hist[done_ids, -1] = proprio[done_ids]

        obs = self._assemble_obs(proprio)
        self._obs_buf = obs
        self._critic_obs_buf = obs.clone()
        costs = self._compute_costs()
        self._last_dof_vel = self.unwrapped.scene["robot"].data.joint_vel.clone()

        # Runner expects time_outs in infos for bootstrap.
        infos: dict[str, Any] = {}
        if extras is None:
            extras = {}
        infos["time_outs"] = truncated.to(dtype=torch.bool)
        if "log" in extras:
            infos["episode"] = extras["log"]
        infos["depth"] = None
        return obs, obs.clone(), rew.to(self.device), costs, dones.to(self.device), infos

    # ------------------------------------------------------------------
    # Observation builders
    # ------------------------------------------------------------------
    def _sync_episode_length(self):
        self.episode_length_buf = self.unwrapped.episode_length_buf

    def _build_proprio(self) -> torch.Tensor:
        robot: Articulation = self.unwrapped.scene["robot"]
        cmd = self.unwrapped.command_manager.get_command("base_velocity")[:, :3]
        q = robot.data.joint_pos - robot.data.default_joint_pos
        qd = robot.data.joint_vel - robot.data.default_joint_vel
        # Expect 12 joints on arm robot; pad/truncate defensively.
        q = self._fit(q, 12)
        qd = self._fit(qd, 12)
        act = self._fit(self._last_action, 6)
        proprio = torch.cat(
            [
                robot.data.root_ang_vel_b,
                robot.data.projected_gravity_b,
                cmd,
                q,
                qd,
                act,
            ],
            dim=-1,
        )
        assert proprio.shape[-1] == self.N_PROPRIO
        return torch.nan_to_num(proprio, nan=0.0, posinf=0.0, neginf=0.0)

    def _build_scan(self) -> torch.Tensor:
        sensor: RayCaster = self.unwrapped.scene.sensors["height_scanner"]
        # Same convention as isaaclab.envs.mdp.height_scan; offset = nominal walk height.
        scan = (
            sensor.data.pos_w[:, 2].unsqueeze(1)
            - sensor.data.ray_hits_w[..., 2]
            - self.height_scan_offset
        )
        scan = torch.nan_to_num(scan, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
        return self._fit(scan, self.N_SCAN)

    def _build_priv(self) -> torch.Tensor:
        robot: Articulation = self.unwrapped.scene["robot"]
        contact: ContactSensor = self.unwrapped.scene.sensors["contact_forces"]
        lin = robot.data.root_lin_vel_b
        height = (robot.data.root_pos_w[:, 2] - self.unwrapped.scene.env_origins[:, 2]).unsqueeze(-1)
        # Contact flags for wheels + base (first few bodies).
        n_bodies = contact.data.net_forces_w.shape[1]
        force_norm = torch.norm(contact.data.net_forces_w, dim=-1)
        contact_flags = (force_norm > 1.0).float()
        contact_flags = self._fit(contact_flags, 8)
        # Applied torque magnitude (pad).
        torque = torch.norm(robot.data.applied_torque, dim=-1, keepdim=True)
        if robot.data.applied_torque.ndim == 2:
            torque = robot.data.applied_torque
        torque = self._fit(torque, 12)
        priv = torch.cat([lin, height, contact_flags, torque[:, :5]], dim=-1)
        priv = self._fit(priv, self.N_PRIV)
        return torch.nan_to_num(priv, nan=0.0, posinf=0.0, neginf=0.0)

    def _assemble_obs(self, proprio: torch.Tensor) -> torch.Tensor:
        scan = self._build_scan()
        priv = self._build_priv()
        hist = self._proprio_hist.reshape(self.num_envs, -1)
        return torch.cat([proprio, scan, priv, hist], dim=-1)

    @staticmethod
    def _fit(t: torch.Tensor, dim: int) -> torch.Tensor:
        if t.shape[-1] == dim:
            return t
        if t.shape[-1] > dim:
            return t[..., :dim]
        pad = torch.zeros(*t.shape[:-1], dim - t.shape[-1], device=t.device, dtype=t.dtype)
        return torch.cat([t, pad], dim=-1)

    # ------------------------------------------------------------------
    # Costs — formulas from tita ``legged_robot._cost_*`` (constraint cfg)
    # ------------------------------------------------------------------
    def _compute_costs(self) -> torch.Tensor:
        robot: Articulation = self.unwrapped.scene["robot"]
        contact: ContactSensor = self.unwrapped.scene.sensors["contact_forces"]
        dt = self.unwrapped.step_dt
        costs = torch.zeros(self.num_envs, self.NUM_COSTS, device=self.device)

        q = robot.data.joint_pos
        qd = robot.data.joint_vel
        tau = robot.data.applied_torque

        # 0 pos_limit — tita uses hard dof_pos_limits (binary any-out)
        q_lim = getattr(robot.data, "joint_pos_limits", None)
        if q_lim is None or q_lim.numel() == 0:
            q_lim = robot.data.soft_joint_pos_limits
        if q_lim is not None and q_lim.numel() > 0:
            costs[:, 0] = ((q < q_lim[..., 0]) | (q > q_lim[..., 1])).any(dim=-1).float()

        # 1 torque_limit — |tau| > soft_torque_limit * effort_lim
        effort_lim = robot.data.joint_effort_limits
        if effort_lim is not None and effort_lim.numel() > 0:
            costs[:, 1] = (torch.abs(tau) > self.soft_torque_limit * effort_lim).any(dim=-1).float()

        # 2 dof_vel_limits
        vel_lim = robot.data.joint_vel_limits
        if vel_lim is not None and vel_lim.numel() > 0:
            costs[:, 2] = (torch.abs(qd) > self.soft_dof_vel_limit * vel_lim).any(dim=-1).float()

        # 3 acc_smoothness — mean excess over vel_lim/(2*dt)
        if self._last_dof_vel is not None:
            acc = (self._last_dof_vel - qd) / max(dt, 1e-4)
            if vel_lim is not None and vel_lim.numel() > 0:
                acc_lim = vel_lim / (2.0 * max(dt, 1e-4))
                costs[:, 3] = torch.mean(torch.clamp(torch.abs(acc) - acc_lim, min=0.0), dim=-1)
            else:
                costs[:, 3] = torch.mean(torch.abs(acc), dim=-1) * 0.01

        # 4 feet_contact_forces — any wheel |F| > max_contact_force (tita: 500)
        wheel_f = torch.norm(contact.data.net_forces_w[:, self._wheel_ids, :], dim=-1)
        costs[:, 4] = (wheel_f > self.max_contact_force).any(dim=-1).float()

        # 5 stumble — |F_xy| > 5 * |F_z| on any wheel
        f_xy = torch.norm(contact.data.net_forces_w[:, self._wheel_ids, :2], dim=-1)
        f_z = torch.abs(contact.data.net_forces_w[:, self._wheel_ids, 2])
        costs[:, 5] = (f_xy > 5.0 * f_z).any(dim=-1).float()

        return torch.nan_to_num(costs * dt, nan=0.0, posinf=0.0, neginf=0.0)
