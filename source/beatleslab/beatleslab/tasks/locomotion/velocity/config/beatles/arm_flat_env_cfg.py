from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import beatleslab.tasks.locomotion.velocity.mdp as mdp
from beatleslab.assets import BEATLES_ARM_CFG

from .flat_env_cfg import BeatlesFlatEnvCfg, BeatlesFlatEnvCfg_PLAY

# Body link names in wheeled_arm.usd (NOT wheeled_legged URDF TighR/ShankR):
# left/right_hip_link, left/right_knee_link, left/right_wheel_link
_ARM_UNDESIRED_CONTACT_BODIES = [
    "left_hip_link",
    "right_hip_link",
    "left_knee_link",
    "right_knee_link",
    "arm.*",
    "claw.*",
]
_RECOVERY_LEG_SCRAPE_BODIES = ["left_hip_link", "right_hip_link", "left_knee_link", "right_knee_link"]
_RECOVERY_ARM_CONTACT_BODIES = ["arm.*", "claw.*"]

# joint name patterns that work for both HipL/HubL and left_hip/left_wheel naming
_LEG_HIP_JOINTS = [".*[Hh]ip.*"]
_LEG_KNEE_JOINTS = [".*[Kk]nee.*"]
_LEG_WHEEL_JOINTS = [".*Hub.*"]
_ARM_JOINTS = [".*[Aa]rm.*", ".*[Cc]law.*"]
# Used by multi-skill / recovery stand-track (not by flat/rough walk rewards).
_LEG_MIRROR_RIGHT = ["HipR", "KneeR"]
_LEG_MIRROR_LEFT = ["HipL", "KneeL"]


def _apply_arm_shared_rewards(rewards) -> None:
    """Shared locomotion penalties for arm robot (flat / rough walk)."""
    rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS
    )
    rewards.joint_deviation_legs.weight = -0.25
    rewards.action_rate_l2.weight = -0.05
    rewards.dof_acc_l2.weight = -2.0e-6
    rewards.base_height = RewTerm(
        func=mdp.base_height_l2_relative,
        weight=-12.0,
        params={"target_height": 0.40, "asset_cfg": SceneEntityCfg("robot")},
    )
    rewards.leg_joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS)},
    )
    rewards.joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ARM_JOINTS)},
    )
    # HipR≈-HipL, KneeR≈-KneeL — without this, walk policies often look crooked.
    rewards.leg_mirror_symmetry = RewTerm(
        func=mdp.leg_mirror_symmetry_l2,
        weight=-1.2,
        params={
            "right_joint_names": _LEG_MIRROR_RIGHT,
            "left_joint_names": _LEG_MIRROR_LEFT,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    rewards.wheel_vel_symmetry = RewTerm(
        func=mdp.wheel_vel_symmetry_l2,
        weight=-0.15,
        params={
            "command_name": "base_velocity",
            "right_wheel_name": "HubR",
            "left_wheel_name": "HubL",
            "ang_vel_threshold": 0.25,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


def _configure_arm_robot(env_cfg) -> None:
    """Apply wheeled-arm robot overrides shared by train and play configs."""
    env_cfg.scene.robot = BEATLES_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # start on flat ground; gravel + arm payload makes early training unstable
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    env_cfg.scene.terrain.max_init_terrain_level = None

    # only control the leg joints during locomotion pre-training
    env_cfg.actions.joint_pos.joint_names = _LEG_HIP_JOINTS + _LEG_KNEE_JOINTS
    env_cfg.actions.joint_vel.joint_names = _LEG_WHEEL_JOINTS
    env_cfg.actions.joint_pos.scale = 0.28

    # velocity command ranges for arm walk (flat / rough)
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

    env_cfg.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names=_ARM_UNDESIRED_CONTACT_BODIES
    )
    _apply_arm_shared_rewards(env_cfg.rewards)

    # reduce aggressive randomization that destabilizes the heavier arm platform
    env_cfg.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 2.0)
    env_cfg.events.reset_base.params["velocity_range"] = {
        "x": (-0.1, 0.1),
        "y": (-0.1, 0.1),
        "z": (-0.1, 0.1),
        "roll": (-0.1, 0.1),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.1, 0.1),
    }
    env_cfg.events.reset_robot_joints.params["position_range"] = (0.95, 1.05)
    env_cfg.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS + _LEG_WHEEL_JOINTS
    )
    env_cfg.events.push_robot = None


@configclass
class BeatlesArmFlatEnvCfg(BeatlesFlatEnvCfg):
    """Locomotion training for the wheeled-legged robot with a fixed arm pose."""

    def __post_init__(self):
        super().__post_init__()
        _configure_arm_robot(self)


@configclass
class BeatlesArmFlatEnvCfg_PLAY(BeatlesFlatEnvCfg_PLAY):
    """Play/evaluation config for the wheeled-legged robot with arm."""

    def __post_init__(self):
        super().__post_init__()
        _configure_arm_robot(self)
