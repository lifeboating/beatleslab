from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class BeablesFlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Shared PPO defaults for arm walk / recovery (plain MLP)."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "beatles_flat"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class BeatlesArmFlatPPORunnerCfg(BeablesFlatPPORunnerCfg):
    """Arm walk on plane @ h=0.40."""

    experiment_name = "beatles_arm_flat"
    max_iterations = 1500
    run_name = "walk_h040"


@configclass
class BeatlesArmRoughPPORunnerCfg(BeatlesArmFlatPPORunnerCfg):
    """Multi-terrain arm walk @ h=0.40 with terrain-level curriculum."""

    experiment_name = "beatles_arm_rough"
    max_iterations = 3000
    run_name = "walk_h040_rough"


@configclass
class BeatlesArmRecoveryStandTrackPPORunnerCfg(BeablesFlatPPORunnerCfg):
    """Plain PPO stand-track recovery: belly + legs-behind → crouch stand."""

    experiment_name = "beatles_arm_recovery_stand_track"
    run_name = "scratch_stage2_pitch_damp"
    max_iterations = 2000
    save_interval = 100
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
