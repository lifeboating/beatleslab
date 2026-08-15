from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import beatleslab.tasks.locomotion.velocity.mdp as mdp
from beatleslab.assets import BEATLES_ARM_CFG
from beatleslab.tasks.locomotion.velocity.mdp.recovery_poses import (
    DEFAULT_STAND_JOINT_POS,
    DEFAULT_STAND_ROOT_HEIGHT,
    FALLEN_ROOT_PITCH,
    FALLEN_ROOT_Z,
    FLAT_BELLY_BACK_LEG_JOINT_POS,
    FLAT_BELLY_ROOT_PITCH,
    FLAT_BELLY_ROOT_Z,
    FLAT_BELLY_SAFE_LEG_JOINT_POS,
    RECOVERY_ARM_JOINT_POS,
    RECOVERY_FALLEN_JOINT_POS,
    RECOVERY_SUPINE_LEGS_UP_JOINT_POS,
)

from .arm_flat_env_cfg import (
    _ARM_JOINTS,
    _ARM_UNDESIRED_CONTACT_BODIES,
    _LEG_HIP_JOINTS,
    _LEG_KNEE_JOINTS,
    _LEG_MIRROR_LEFT,
    _LEG_MIRROR_RIGHT,
    _configure_arm_robot,
)
from .flat_env_cfg import BeatlesFlatEnvCfg, BeatlesFlatEnvCfg_PLAY, ObservationsCfg

SKILL_COMMAND_NAME = "skill"
_LOCOMOTION_GATE = {
    "skill_command_name": SKILL_COMMAND_NAME,
    "skill_id": mdp.LOCOMOTION,
}
_RECOVERY_GATE = {
    "skill_command_name": SKILL_COMMAND_NAME,
    "skill_id": mdp.RECOVERY,
}
_RECOVERY_WHEELS = ["right_wheel_link", "left_wheel_link"]
_RECOVERY_VEL_ZERO = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (0.0, 0.0),
}


def _apply_recovery_robot_actuators(env_cfg, *, for_play: bool = False) -> None:
    """Hip/knee PD gains for stand-track recovery (policy holds upright without external assist)."""
    recovery_robot = BEATLES_ARM_CFG.copy()
    recovery_robot.actuators["Hip"].stiffness = 32.0
    recovery_robot.actuators["Hip"].damping = 3.0
    recovery_robot.actuators["Hip"].effort_limit = 48.0
    recovery_robot.actuators["Knee"].stiffness = 28.0
    recovery_robot.actuators["Knee"].damping = 2.5
    recovery_robot.actuators["Knee"].effort_limit = 42.0
    if not for_play:
        # Hub stays velocity-controlled (stiffness=0); extra damping resists free spin during lever.
        recovery_robot.actuators["Hub"].stiffness = 0.0
        recovery_robot.actuators["Hub"].damping = 4.0
        recovery_robot.actuators["Hub"].effort_limit = 25.0
        recovery_robot.spawn.rigid_props.max_depenetration_velocity = 0.5
        recovery_robot.spawn.rigid_props.max_linear_velocity = 20.0
        recovery_robot.spawn.rigid_props.max_angular_velocity = 30.0
        recovery_robot.spawn.articulation_props.solver_position_iteration_count = 8
        recovery_robot.spawn.articulation_props.solver_velocity_iteration_count = 6
    env_cfg.scene.robot = recovery_robot.replace(prim_path="{ENV_REGEX_NS}/Robot")


def _apply_recovery_physics_material(env_cfg) -> None:
    """Higher wheel-ground friction for recovery lever (reduce slip during stand-up)."""
    env_cfg.events.physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.9, 1.3),
            "dynamic_friction_range": (0.85, 1.15),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 32,
        },
    )


def _apply_flat_belly_level_spawn(
    env_cfg,
    *,
    joint_noise: float = 0.0,
    for_play: bool = False,
    leg_mode: str = "back",
) -> None:
    """Chassis flat on ground (pitch=0).

    ``leg_mode``:
      - ``"back"``: fixed legs behind chassis (curriculum stage 1).
      - ``"front"``: fixed legs folded over the nose.
      - ``"random"``: FRONT/BACK random clear-ground sampling (later curriculum).
    """
    params = env_cfg.events.reset_base.params
    params["recovery_belly_down_only"] = False
    params["recovery_plant_spawn_fraction"] = 0.0
    params["recovery_arm_joint_pos"] = dict(RECOVERY_ARM_JOINT_POS)
    params["recovery_velocity_range"] = dict(_RECOVERY_VEL_ZERO)
    params["recovery_joint_position_noise"] = joint_noise

    if leg_mode == "random":
        params["recovery_random_leg_joints"] = True
        params["recovery_random_legs_clear_ground"] = True
        params["recovery_fixed_leg_joint_pos"] = None
    elif leg_mode == "front":
        params["recovery_random_leg_joints"] = False
        params["recovery_random_legs_clear_ground"] = False
        params["recovery_fixed_leg_joint_pos"] = dict(FLAT_BELLY_SAFE_LEG_JOINT_POS)
    else:
        # Default / "back": fixed aft-leg curriculum start.
        params["recovery_random_leg_joints"] = False
        params["recovery_random_legs_clear_ground"] = False
        params["recovery_fixed_leg_joint_pos"] = dict(FLAT_BELLY_BACK_LEG_JOINT_POS)

    if for_play or leg_mode != "random":
        # Fixed curriculum / play: lock root so every episode starts the same.
        params["recovery_pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (FLAT_BELLY_ROOT_Z, FLAT_BELLY_ROOT_Z),
            "roll": (0.0, 0.0),
            "pitch": (FLAT_BELLY_ROOT_PITCH, FLAT_BELLY_ROOT_PITCH),
            "yaw": (0.0, 0.0),
        }
    else:
        params["recovery_pose_range"] = {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (FLAT_BELLY_ROOT_Z, FLAT_BELLY_ROOT_Z + 0.015),
            "roll": (-0.03, 0.03),
            "pitch": (FLAT_BELLY_ROOT_PITCH, FLAT_BELLY_ROOT_PITCH),
            "yaw": (-0.5, 0.5),
        }


@configclass
class MultiSkillCommandsCfg:
    """Command specifications for multi-skill training."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.05,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5), heading=(-math.pi, math.pi)
        ),
    )
    skill = mdp.SkillCommandCfg(
        skill_probs=(0.4, 0.6),
        selection_mode="random",
    )


@configclass
class MultiSkillObservationsCfg(ObservationsCfg):
    """Observations with skill indicator for unified multi-skill policy."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        skill_indicator = ObsTerm(func=mdp.skill_indicator, params={"command_name": SKILL_COMMAND_NAME})

    @configclass
    class CriticCfg(PolicyCfg):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        body_contact = ObsTerm(func=mdp.body_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class MultiSkillRewardsCfg:
    """Skill-conditioned reward terms with flat locomotion penalties synced from arm_flat."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp_gated,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            **_LOCOMOTION_GATE,
        },
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp_gated,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "std": math.sqrt(0.25),
            **_LOCOMOTION_GATE,
        },
    )
    recovery_action_rate = RewTerm(
        func=mdp.action_rate_l2_gated,
        weight=-0.06,
        params=_RECOVERY_GATE,
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(
        func=mdp.energy_gated,
        weight=-1e-3,
        params=_LOCOMOTION_GATE,
    )
    dof_acc_l2 = RewTerm(
        func=mdp.dof_acc_l2_gated,
        weight=-2.5e-7,
        params=_LOCOMOTION_GATE,
    )
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2_gated,
        weight=-0.05,
        params=_LOCOMOTION_GATE,
    )
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2_gated,
        weight=-5.0,
        params=_LOCOMOTION_GATE,
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=_ARM_UNDESIRED_CONTACT_BODIES), "threshold": 0.5},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1_gated,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS), **_LOCOMOTION_GATE},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1_gated,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ARM_JOINTS), **_LOCOMOTION_GATE},
    )
    leg_mirror_symmetry = RewTerm(
        func=mdp.leg_mirror_symmetry_l2_gated,
        weight=-1.5,
        params={
            "right_joint_names": _LEG_MIRROR_RIGHT,
            "left_joint_names": _LEG_MIRROR_LEFT,
            "asset_cfg": SceneEntityCfg("robot"),
            **_LOCOMOTION_GATE,
        },
    )
    wheel_vel_symmetry = RewTerm(
        func=mdp.wheel_vel_symmetry_l2_gated,
        weight=-0.2,
        params={
            "command_name": "base_velocity",
            "right_wheel_name": "HubR",
            "left_wheel_name": "HubL",
            "ang_vel_threshold": 0.25,
            "asset_cfg": SceneEntityCfg("robot"),
            **_LOCOMOTION_GATE,
        },
    )


@configclass
class MultiSkillTerminationsCfg:
    """Termination terms with skill-aware base contact."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact_if_locomotion,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]),
            "threshold": 1.0,
            "skill_command_name": SKILL_COMMAND_NAME,
        },
    )


_RECOVERY_WHEEL_SENSOR = SceneEntityCfg("contact_forces", body_names=_RECOVERY_WHEELS)


def _keep_only_reward_terms(rewards_cfg, active: frozenset[str]) -> None:
    """Drop unused reward terms (None) so they are omitted from compute and logs."""
    for name in list(rewards_cfg.__dict__):
        if name.startswith("_"):
            continue
        if name not in active:
            setattr(rewards_cfg, name, None)


def _configure_multi_skill(env_cfg, *, auto_selector: bool) -> None:
    """Apply MUJICA-style multi-skill settings on top of the arm robot config."""
    _configure_arm_robot(env_cfg)

    env_cfg.commands = MultiSkillCommandsCfg()
    env_cfg.observations = MultiSkillObservationsCfg()
    env_cfg.rewards = MultiSkillRewardsCfg()
    env_cfg.terminations = MultiSkillTerminationsCfg()

    # sync anti-sway + height penalties from flat (locomotion-gated where needed)
    env_cfg.rewards.joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1_gated,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS), **_LOCOMOTION_GATE},
    )
    env_cfg.rewards.dof_acc_l2 = RewTerm(
        func=mdp.dof_acc_l2_gated,
        weight=-2.0e-6,
        params=_LOCOMOTION_GATE,
    )
    # larger leg action range helps explosive stand-up during recovery
    env_cfg.actions.joint_pos.scale = 0.36
    env_cfg.rewards.base_height = RewTerm(
        func=mdp.base_height_l2_relative_gated,
        weight=-12.0,
        params={
            "target_height": DEFAULT_STAND_ROOT_HEIGHT,
            "asset_cfg": SceneEntityCfg("robot"),
            **_LOCOMOTION_GATE,
        },
    )
    env_cfg.rewards.leg_joint_vel = RewTerm(
        func=mdp.joint_vel_l2_gated,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS), **_LOCOMOTION_GATE},
    )
    env_cfg.rewards.action_rate_l2.weight = -0.08

    # joints are reset inside reset_robot_by_skill; disable the generic joint reset
    env_cfg.events.reset_robot_joints = None

    # locomotion episodes: occasional pushes teach fall -> recovery transitions
    if not auto_selector:
        env_cfg.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8.0, 14.0),
            params={"velocity_range": {"x": (-0.9, 0.9), "y": (-0.9, 0.9)}},
        )

    env_cfg.commands.skill.selection_mode = "auto" if auto_selector else "random"

    env_cfg.events.reset_base = EventTerm(
        func=mdp.reset_robot_by_skill,
        mode="reset",
        params={
            "skill_command_name": SKILL_COMMAND_NAME,
            "locomotion_pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "locomotion_velocity_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (-0.1, 0.1),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.1, 0.1),
            },
            "recovery_pose_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (FALLEN_ROOT_Z - 0.03, FALLEN_ROOT_Z + 0.03),
                "roll": (-0.15, 0.15),
                "pitch": (FALLEN_ROOT_PITCH - 0.05, FALLEN_ROOT_PITCH + 0.05),
                "yaw": (-0.5, 0.5),
            },
            "recovery_velocity_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.05, 0.05),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.1, 0.1),
            },
            "locomotion_joint_position_range": (0.95, 1.05),
            "recovery_joint_position_noise": 0.15,
            "recovery_belly_down_only": False,
            "recovery_brace_joint_pos_head_down": RECOVERY_FALLEN_JOINT_POS,
            "recovery_brace_joint_pos_supine": RECOVERY_SUPINE_LEGS_UP_JOINT_POS,
            "recovery_plant_spawn_fraction": 0.0,
            "recovery_plant_pose_range": None,
            "recovery_plant_joint_pos": None,
            "recovery_plant_joint_noise": 0.05,
        },
    )


@configclass
class BeatlesArmMultiSkillEnvCfg(BeatlesFlatEnvCfg):
    """Unified multi-skill training: locomotion + recovery in one policy."""

    def __post_init__(self):
        super().__post_init__()
        _configure_multi_skill(self, auto_selector=False)


@configclass
class BeatlesArmMultiSkillEnvCfg_PLAY(BeatlesFlatEnvCfg_PLAY):
    """Play config with proprioception-based auto skill switching."""

    def __post_init__(self):
        super().__post_init__()
        _configure_multi_skill(self, auto_selector=True)

        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.observations.policy.enable_corruption = False


_STAND_TRACK_REWARD_TERMS = frozenset({
    "recovery_track_stand_joint",
    "recovery_track_height",
    "recovery_stand_orient",
    "recovery_stand_ang_vel_z",
    "recovery_stand_ang_vel_xy",
    "recovery_wheel_load",
    "recovery_leg_mirror",
    "recovery_leg_joint_vel",
    "recovery_stand_action_rate",
    "termination_penalty",
})
_STAND_TRACK_TERMINATION_TERMS = frozenset({
    "time_out",
    "base_contact",
    "recovery_idle_ground",
})
_STAND_TRACK_BASE_SENSOR = SceneEntityCfg("contact_forces", body_names=["base_link"])


def _apply_recovery_stand_track(env_cfg) -> None:
    """Minimal MDP: belly + legs-behind → track crouch stand."""
    gate = {**_RECOVERY_GATE}
    _ROBOT_WEIGHT_N = 75.0  # ~7.6 kg * g
    env_cfg.rewards.recovery_track_stand_joint = RewTerm(
        func=mdp.recovery_track_stand_joint_exp,
        weight=3.0,
        params={
            **gate,
            # DEFAULT_STAND == RECOVERY_CROUCH (±0.48/±0.42 @ h≈0.40).
            "target_joint_pos": dict(DEFAULT_STAND_JOINT_POS),
            "std": 0.45,
        },
    )
    # Height tracking only — slightly wider std so stand fine-tune is less twitchy.
    env_cfg.rewards.recovery_track_height = RewTerm(
        func=mdp.recovery_track_height_exp,
        weight=1.0,
        params={
            **gate,
            "target_height": DEFAULT_STAND_ROOT_HEIGHT,
            "std": 0.16,
        },
    )
    # Attitude: penalty only (no upright reward).
    env_cfg.rewards.recovery_stand_orient = RewTerm(
        func=mdp.flat_orientation_l2_gated,
        weight=-2.5,
        params={**gate},
    )
    # Yaw-rate penalty after stand (height-gated; get-up twist lightly allowed).
    env_cfg.rewards.recovery_stand_ang_vel_z = RewTerm(
        func=mdp.recovery_stand_ang_vel_z_l2,
        weight=-0.75,
        params={
            **gate,
            "min_height": 0.28,
            "target_height": DEFAULT_STAND_ROOT_HEIGHT,
        },
    )
    # Stage-2 pitch/roll rate damping (anti-nod after stand).
    env_cfg.rewards.recovery_stand_ang_vel_xy = RewTerm(
        func=mdp.recovery_stand_ang_vel_xy_l2,
        weight=-0.4,
        params={
            **gate,
            "stage2_min_height": 0.30,
            "stage2_full_height": 0.35,
        },
    )
    # Stage-2 only (h≳0.35): each wheel ~W/2. Off during get-up (stage 1).
    env_cfg.rewards.recovery_wheel_load = RewTerm(
        func=mdp.recovery_wheel_load_exp,
        weight=2.0,
        params={
            **gate,
            "sensor_cfg": _RECOVERY_WHEEL_SENSOR,
            "robot_weight_n": _ROBOT_WEIGHT_N,
            "per_wheel": True,
            "stage2_min_height": 0.30,
            "stage2_full_height": 0.35,
        },
    )
    # Stage-2 only: L/R hip+knee mirror. Off during get-up (stage 1).
    env_cfg.rewards.recovery_leg_mirror = RewTerm(
        func=mdp.leg_mirror_symmetry_l2_gated,
        weight=-1.5,
        params={
            **gate,
            "right_joint_names": _LEG_MIRROR_RIGHT,
            "left_joint_names": _LEG_MIRROR_LEFT,
            "asset_cfg": SceneEntityCfg("robot"),
            "stage2_min_height": 0.30,
            "stage2_full_height": 0.35,
        },
    )
    # Direct anti-stomp on Hip/Knee (≠ action_rate).
    env_cfg.rewards.recovery_leg_joint_vel = RewTerm(
        func=mdp.joint_vel_l2_gated,
        weight=-0.02,
        params={
            **gate,
            "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_HIP_JOINTS + _LEG_KNEE_JOINTS),
        },
    )
    # Mild action smoothness; keep modest so get-up torques still allowed.
    env_cfg.rewards.recovery_stand_action_rate = RewTerm(
        func=mdp.action_rate_l2_gated,
        weight=-0.10,
        params={**gate},
    )
    env_cfg.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-50.0)
    _keep_only_reward_terms(env_cfg.rewards, _STAND_TRACK_REWARD_TERMS)
    # Hard cut if chassis stays grounded too long (fires termination_penalty).
    env_cfg.terminations.recovery_idle_ground = DoneTerm(
        func=mdp.recovery_idle_ground_contact,
        params={
            **gate,
            "max_contact_time_s": 4.0,
            "threshold": 1.0,
            "sensor_cfg": _STAND_TRACK_BASE_SENSOR,
        },
    )


@configclass
class BeatlesArmMultiSkillEnvCfg_RECOVERY_STAND_TRACK_TRAIN(BeatlesArmMultiSkillEnvCfg):
    """Stand-track curriculum stage 1: fixed belly + legs-behind → crouch stand.

    Later: switch ``leg_mode`` to ``\"random\"`` for FRONT/BACK diversity.
    Policy outputs joint targets + PD (no external assist).
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.skill.selection_mode = "random"
        self.commands.skill.skill_probs = (0.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.events.push_robot = None
        self.episode_length_s = 10.0
        _apply_recovery_robot_actuators(self)
        _apply_recovery_physics_material(self)
        _apply_flat_belly_level_spawn(self, joint_noise=0.0, for_play=False, leg_mode="back")
        self.actions.joint_pos.scale = 0.55
        self.actions.joint_vel.scale = 0.30
        _apply_recovery_stand_track(self)


@configclass
class BeatlesArmMultiSkillEnvCfg_RECOVERY_STAND_TRACK_PLAY(BeatlesArmMultiSkillEnvCfg_PLAY):
    """Play stand-track from fixed belly + legs-behind (curriculum stage 1)."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.skill.selection_mode = "random"
        self.commands.skill.skill_probs = (0.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.events.push_robot = None
        self.episode_length_s = 10.0
        self.scene.num_envs = 1
        _apply_recovery_robot_actuators(self)
        _apply_recovery_physics_material(self)
        self.actions.joint_pos.scale = 0.55
        self.actions.joint_vel.scale = 0.30
        _apply_flat_belly_level_spawn(self, joint_noise=0.0, for_play=True, leg_mode="back")
        # Do not re-pin spawn joints — legs should fall / settle under gravity.
        if hasattr(self.events, "recovery_spawn_settle"):
            self.events.recovery_spawn_settle = None
        _apply_recovery_stand_track(self)
