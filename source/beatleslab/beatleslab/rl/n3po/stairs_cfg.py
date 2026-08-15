"""N3PO / BarlowTwins train config for Beatles Arm Stairs (tita-style)."""

from __future__ import annotations


def get_stairs_n3po_train_cfg(
    *,
    max_iterations: int = 5000,
    num_steps_per_env: int = 24,
    resume: bool = False,
    resume_path: str | None = None,
    run_name: str = "stairs_n3po",
    experiment_name: str = "beatles_arm_stairs_n3po",
) -> dict:
    """Dict consumed by ``OnConstraintPolicyRunner`` (same schema as tita)."""
    return {
        "runner": {
            "run_name": run_name,
            "experiment_name": experiment_name,
            "policy_class_name": "ActorCriticBarlowTwins",
            "runner_class_name": "OnConstraintPolicyRunner",
            "algorithm_class_name": "NP3O",
            "max_iterations": max_iterations,
            "num_steps_per_env": num_steps_per_env,
            "save_interval": 100,
            "resume": resume,
            "resume_path": resume_path,
        },
        "policy": {
            "init_noise_std": 1.0,
            "continue_from_last_std": True,
            "scan_encoder_dims": [128, 64, 32],
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "priv_encoder_dims": [],
            "activation": "elu",
            "tanh_encoder_output": False,
            "num_costs": 6,
            "teacher_act": True,
            "imi_flag": True,
        },
        "algorithm": {
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 0.01,
            "cost_value_loss_coef": 0.1,
            "cost_viol_loss_coef": 0.1,
            "dagger_update_freq": 20,
            "priv_reg_coef_schedual": [0, 0, 0],
        },
        "depth_encoder": {
            "if_depth": False,
            "depth_shape": (87, 58),
            "buffer_len": 2,
            "hidden_dims": 512,
            "learning_rate": 1.0e-3,
            "num_steps_per_env": num_steps_per_env,
        },
    }
