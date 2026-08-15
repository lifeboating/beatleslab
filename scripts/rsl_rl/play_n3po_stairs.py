# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a N3PO stairs policy. Existing PPO play.py is unchanged."""

from __future__ import annotations

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play N3PO stairs policy.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Beatles-Arm-Stairs-Play")
parser.add_argument("--checkpoint", type=str, required=True, help="N3PO model_*.pt path.")
parser.add_argument("--real_time", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab_tasks.utils.hydra import hydra_task_config

import beatleslab.tasks  # noqa: F401
from beatleslab.rl.n3po import OnConstraintPolicyRunner
from beatleslab.rl.n3po.stairs_cfg import get_stairs_n3po_train_cfg
from beatleslab.rl.n3po.vec_env import N3POStairsVecEnv


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    n3po_env = N3POStairsVecEnv(env)
    train_cfg = get_stairs_n3po_train_cfg(resume=False)
    runner = OnConstraintPolicyRunner(n3po_env, train_cfg, log_dir=None, device=str(n3po_env.device))
    runner.load(args_cli.checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device=str(n3po_env.device))

    obs = n3po_env.get_observations()
    dt = env.unwrapped.step_dt
    while simulation_app.is_running():
        t0 = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _, _, _ = n3po_env.step(actions)
        if args_cli.real_time:
            sleep = dt - (time.time() - t0)
            if sleep > 0:
                time.sleep(sleep)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
