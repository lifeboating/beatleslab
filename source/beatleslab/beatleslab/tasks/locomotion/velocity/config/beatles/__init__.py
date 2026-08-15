import gymnasium as gym

from . import agents, arm_flat_env_cfg, arm_rough_env_cfg, arm_stairs_env_cfg, multi_skill_env_cfg

##
# Active Gym environments (walk + stand-track recovery).
# PPO tasks below are unchanged; Stairs is also usable with N3PO scripts.
##

gym.register(
    id="Beatles-Arm-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_flat_env_cfg.BeatlesArmFlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmFlatPPORunnerCfg",
    },
)

gym.register(
    id="Beatles-Arm-Flat-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_flat_env_cfg.BeatlesArmFlatEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmFlatPPORunnerCfg",
    },
)

gym.register(
    id="Beatles-Arm-Rough",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_rough_env_cfg.BeatlesArmRoughEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmRoughPPORunnerCfg",
    },
)

gym.register(
    id="Beatles-Arm-Rough-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_rough_env_cfg.BeatlesArmRoughEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmRoughPPORunnerCfg",
    },
)

gym.register(
    id="Beatles-Arm-Rough-StairsDown-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_rough_env_cfg.BeatlesArmRoughStairsDownEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmRoughPPORunnerCfg",
    },
)

# Stairs (wide tread + height scan). Train with scripts/rsl_rl/train_n3po_stairs.py
# (N3PO). The rsl_rl_cfg_entry_point is only a Hydra placeholder — do not use stock
# train.py for this task unless you intentionally want plain PPO.
gym.register(
    id="Beatles-Arm-Stairs",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_stairs_env_cfg.BeatlesArmStairsEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmRoughPPORunnerCfg",
    },
)

gym.register(
    id="Beatles-Arm-Stairs-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": arm_stairs_env_cfg.BeatlesArmStairsEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmRoughPPORunnerCfg",
    },
)

_STAND_TRACK_AGENT = (
    f"{agents.__name__}.rsl_rl_ppo_cfg:BeatlesArmRecoveryStandTrackPPORunnerCfg"
)

gym.register(
    id="Beatles-Arm-Recovery-StandTrack",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": multi_skill_env_cfg.BeatlesArmMultiSkillEnvCfg_RECOVERY_STAND_TRACK_TRAIN,
        "rsl_rl_cfg_entry_point": _STAND_TRACK_AGENT,
    },
)

gym.register(
    id="Beatles-Arm-Recovery-StandTrack-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": multi_skill_env_cfg.BeatlesArmMultiSkillEnvCfg_RECOVERY_STAND_TRACK_PLAY,
        "rsl_rl_cfg_entry_point": _STAND_TRACK_AGENT,
    },
)
