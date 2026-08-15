from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm

from .skills import LOCOMOTION, RECOVERY

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import SkillCommandCfg


class SkillCommand(CommandTerm):
    """Command generator that outputs a one-hot skill indicator for multi-skill RL."""

    cfg: SkillCommandCfg

    def __init__(self, cfg: SkillCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.num_skills = len(self.cfg.skill_probs)
        self.skill_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.skill_one_hot = torch.zeros(self.num_envs, self.num_skills, device=self.device)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.metrics["active_locomotion"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["active_recovery"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.skill_one_hot

    def _update_metrics(self):
        self.metrics["active_locomotion"] = (self.skill_id == LOCOMOTION).float()
        self.metrics["active_recovery"] = (self.skill_id == RECOVERY).float()

    def _resample_command(self, env_ids: Sequence[int]):
        if self.cfg.selection_mode == "random":
            probs = torch.tensor(self.cfg.skill_probs, device=self.device)
            probs = probs / probs.sum()
            self.skill_id[env_ids] = torch.multinomial(probs, len(env_ids), replacement=True)
        else:
            self.skill_id[env_ids] = LOCOMOTION
        self._write_one_hot(env_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        """Reset metrics/counter; skip skill resample if reset_robot_by_skill already did."""
        if env_ids is None:
            env_ids = slice(None)

        extras = {}
        for metric_name, metric_value in self.metrics.items():
            extras[metric_name] = torch.mean(metric_value[env_ids]).item()
            metric_value[env_ids] = 0.0

        self.command_counter[env_ids] = 0
        if getattr(self._env, "_skill_resampled_on_reset_event", False):
            self._env._skill_resampled_on_reset_event = False
        else:
            self._resample(env_ids)
        return extras

    def _update_command(self):
        if self.cfg.selection_mode != "auto":
            return

        gravity_xy = torch.norm(self.robot.data.projected_gravity_b[:, :2], dim=1)
        height = self.robot.data.root_pos_w[:, 2] - self._env.scene.env_origins[:, 2]

        need_recovery = (gravity_xy > self.cfg.auto_tilt_threshold) | (height < self.cfg.auto_min_base_height)
        is_recovered = (gravity_xy < self.cfg.auto_recover_tilt_threshold) & (height > self.cfg.auto_min_base_height)

        self.skill_id[need_recovery] = RECOVERY
        recover_ids = is_recovered & (self.skill_id == RECOVERY)
        self.skill_id[recover_ids] = LOCOMOTION
        self._write_one_hot(slice(None))

    def _write_one_hot(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids_tensor = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.skill_one_hot[env_ids_tensor] = 0.0
        self.skill_one_hot[env_ids_tensor, self.skill_id[env_ids_tensor]] = 1.0
