from __future__ import annotations

from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass

from .commands import SkillCommand


@configclass
class SkillCommandCfg(CommandTermCfg):
    """Configuration for the multi-skill command generator."""

    class_type: type = SkillCommand

    asset_name: str = "robot"
    """Robot asset used by the auto skill selector."""

    skill_probs: tuple[float, ...] = (0.7, 0.3)
    """Sampling probabilities for [locomotion, recovery] during random training."""

    selection_mode: str = "random"
    """Skill assignment mode: ``random`` (training) or ``auto`` (selector at play time)."""

    auto_tilt_threshold: float = 0.5
    """Switch to recovery when horizontal gravity projection exceeds this value."""

    auto_recover_tilt_threshold: float = 0.25
    """Switch back to locomotion when tilt falls below this value."""

    auto_min_base_height: float = 0.2
    """Switch to recovery when base height falls below this value (meters)."""

    def __post_init__(self):
        # skill is assigned on env reset; keep a large finite interval (inf breaks torch.uniform_)
        self.resampling_time_range = (1.0e6, 1.0e6)
