# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train Beatles Arm Stairs with N3PO (tita stack). Existing PPO train.py is unchanged."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train stairs with N3PO (BarlowTwins).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--task", type=str, default="Beatles-Arm-Stairs", help="Gym task id.")
parser.add_argument("--seed", type=int, default=42, help="Seed.")
parser.add_argument("--max_iterations", type=int, default=5000, help="Learning iterations.")
parser.add_argument("--resume_path", type=str, default=None, help="Optional N3PO checkpoint (.pt).")
parser.add_argument("--run_name", type=str, default="stairs_n3po", help="Run name suffix.")
parser.add_argument("--experiment_name", type=str, default="beatles_arm_stairs_n3po")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---------------------------------------------------------------------------
# After AppLauncher: heavy imports
# ---------------------------------------------------------------------------
import gymnasium as gym
import torch

from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils.hydra import hydra_task_config

import beatleslab.tasks  # noqa: F401
from beatleslab.rl.n3po import OnConstraintPolicyRunner
from beatleslab.rl.n3po.stairs_cfg import get_stairs_n3po_train_cfg
from beatleslab.rl.n3po.vec_env import N3POStairsVecEnv
from beatleslab.rl.n3po.utils.helpers import set_seed


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    """``agent_cfg`` is the PPO registry placeholder; N3PO uses get_stairs_n3po_train_cfg."""
    del agent_cfg
    set_seed(args_cli.seed)
    env_cfg.seed = args_cli.seed
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    # Log dir (parallel to rsl_rl PPO logs, separate experiment name).
    log_root = os.path.abspath(os.path.join("logs", "n3po", args_cli.experiment_name))
    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{args_cli.run_name}")
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    n3po_env = N3POStairsVecEnv(env)

    train_cfg = get_stairs_n3po_train_cfg(
        max_iterations=args_cli.max_iterations,
        resume=bool(args_cli.resume_path),
        resume_path=args_cli.resume_path,
        run_name=args_cli.run_name,
        experiment_name=args_cli.experiment_name,
    )
    dump_yaml(os.path.join(log_dir, "params", "n3po_agent.yaml"), train_cfg)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)

    device = str(n3po_env.device)
    runner = OnConstraintPolicyRunner(n3po_env, train_cfg, log_dir=log_dir, device=device)
    print(f"[INFO] N3PO stairs training → {log_dir}")
    print(
        f"[INFO] obs_dim={n3po_env.num_obs} (prop={n3po_env.N_PROPRIO}, "
        f"scan={n3po_env.N_SCAN}, priv={n3po_env.N_PRIV}, hist={n3po_env.HISTORY_LEN})"
    )
    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
