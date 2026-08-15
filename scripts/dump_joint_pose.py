#!/usr/bin/env python3
"""Print Hip/Knee angles while playing a checkpoint.

Example:
  cd /home/cui/Projects/beatleslab
  python scripts/dump_joint_pose.py \\
    --task Beatles-Arm-Flat-Play \\
    --num_envs 1 \\
    --headless \\
    --load_run 2026-07-26_13-50-29_walk_h032_paper \\
    --checkpoint model_500.pt
"""

from __future__ import annotations

import argparse
import os
import sys

# scripts/rsl_rl helpers
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rsl_rl"))

from isaaclab.app import AppLauncher
import cli_args  # noqa: E402

parser = argparse.ArgumentParser(description="Dump Hip/Knee joint positions from a policy.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import beatleslab.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    import importlib.metadata as metadata
    from packaging import version

    del version
    installed_version = metadata.version("rsl-rl-lib")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint and (os.path.isabs(args_cli.checkpoint) or os.path.sep in args_cli.checkpoint):
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    agent_dict = agent_cfg.to_dict()
    runner = OnPolicyRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    robot = env.unwrapped.scene["robot"]
    names = list(robot.data.joint_names)
    keys = ["HipR", "KneeR", "HipL", "KneeL"]
    idx = [names.index(k) for k in keys]

    obs = env.get_observations()
    buf = []
    with torch.inference_mode():
        for step in range(int(args_cli.steps)):
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy, "reset"):
                policy.reset(dones)
            if step >= int(args_cli.steps) // 2:
                buf.append(robot.data.joint_pos[0, idx].detach().cpu().clone())

    mean = torch.stack(buf, dim=0).mean(dim=0)
    print(f"\n[dump] checkpoint: {resume_path}")
    print(f"[dump] averaged over last {len(buf)} steps (of {args_cli.steps}):")
    for k, v in zip(keys, mean.tolist()):
        print(f"  {k}: {v:.4f} rad  ({v * 57.2958:.1f} deg)")
    print(
        "\nCopy-ready dict:\n"
        f'  {{"HipR": {mean[0]:.3f}, "KneeR": {mean[1]:.3f}, '
        f'"HipL": {mean[2]:.3f}, "KneeL": {mean[3]:.3f}}}'
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
