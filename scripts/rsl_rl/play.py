# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--record_traj",
    action="store_true",
    default=False,
    help="Dump env0 trajectory (actions, joints, root, assist) to NPZ then exit.",
)
parser.add_argument("--record_steps", type=int, default=500, help="Steps to record when --record_traj is set.")
parser.add_argument(
    "--record_path",
    type=str,
    default=None,
    help="Output NPZ path (default: <log_dir>/traj_env0.npz).",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for installed RSL-RL version."""

import importlib.metadata as metadata

from packaging import version

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import beatleslab.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # migrate deprecated fields (e.g. stochastic) for the installed rsl-rl version
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    checkpoint = agent_cfg.load_checkpoint
    if args_cli.checkpoint and (os.path.isabs(args_cli.checkpoint) or os.path.sep in args_cli.checkpoint):
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, checkpoint)

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    agent_dict = agent_cfg.to_dict()
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    policy = runner.get_inference_policy(device=env.unwrapped.device)

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    try:
        if version.parse(installed_version) >= version.parse("4.0.0"):
            runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
            runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
        else:
            if version.parse(installed_version) >= version.parse("2.3.0"):
                policy_nn = runner.alg.policy
            else:
                policy_nn = runner.alg.actor_critic
            if hasattr(policy_nn, "actor_obs_normalizer"):
                normalizer = policy_nn.actor_obs_normalizer
            elif hasattr(policy_nn, "student_obs_normalizer"):
                normalizer = policy_nn.student_obs_normalizer
            else:
                normalizer = None
            export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
            export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
    except Exception as exc:
        print(f"[WARN] Policy export skipped ({exc}).")

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    timestep = 0

    traj_buf: dict[str, list] | None = None
    wheel_sensor_ids: list[int] | None = None
    if args_cli.record_traj:
        robot = env.unwrapped.scene["robot"]
        wheel_names = ["right_wheel_link", "left_wheel_link"]
        contact = env.unwrapped.scene.sensors.get("contact_forces", None)
        if contact is not None:
            try:
                wheel_sensor_ids = list(contact.find_bodies(wheel_names, preserve_order=True)[0])
                print(f"[INFO] Wheel Fz sensor ids (R,L): {wheel_sensor_ids}")
            except Exception as exc:
                print(f"[WARN] Could not resolve wheel bodies on contact sensor: {exc}")
                wheel_sensor_ids = None
        traj_buf = {
            "joint_names": list(robot.data.joint_names),
            "wheel_names": list(wheel_names),
            "actions": [],
            "joint_pos": [],
            "joint_vel": [],
            "root_pos_w": [],
            "root_quat_w": [],
            "root_lin_vel_w": [],
            "root_ang_vel_w": [],
            "projected_gravity_b": [],
            "wheel_fz": [],  # [right, left] abs world-z contact force
            "done": [],
        }
        print(f"[INFO] Recording trajectory for {args_cli.record_steps} steps (env0).")

    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if traj_buf is not None:
                raw = env.unwrapped
                robot = raw.scene["robot"]
                n0 = 0
                traj_buf["actions"].append(actions[n0].detach().cpu())
                traj_buf["joint_pos"].append(robot.data.joint_pos[n0].detach().cpu())
                traj_buf["joint_vel"].append(robot.data.joint_vel[n0].detach().cpu())
                traj_buf["root_pos_w"].append(robot.data.root_pos_w[n0].detach().cpu())
                traj_buf["root_quat_w"].append(robot.data.root_quat_w[n0].detach().cpu())
                traj_buf["root_lin_vel_w"].append(robot.data.root_lin_vel_w[n0].detach().cpu())
                traj_buf["root_ang_vel_w"].append(robot.data.root_ang_vel_w[n0].detach().cpu())
                traj_buf["projected_gravity_b"].append(robot.data.projected_gravity_b[n0].detach().cpu())
                wfz = torch.zeros(2)
                contact = raw.scene.sensors.get("contact_forces", None)
                if contact is not None and wheel_sensor_ids is not None:
                    wfz = torch.abs(contact.data.net_forces_w[n0, wheel_sensor_ids, 2]).detach().cpu()
                traj_buf["wheel_fz"].append(wfz)
                traj_buf["done"].append(dones[0].detach().cpu())
            if version.parse(installed_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            else:
                policy_nn.reset(dones)

        timestep += 1
        if args_cli.video and timestep == args_cli.video_length:
            break
        if args_cli.record_traj and timestep >= args_cli.record_steps:
            break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if traj_buf is not None:
        import numpy as np

        out = args_cli.record_path or os.path.join(log_dir, "traj_env0.npz")
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        payload = {
            "dt": np.float32(dt),
            "checkpoint": resume_path,
            "task": args_cli.task,
            "joint_names": np.array(traj_buf["joint_names"]),
            "wheel_names": np.array(traj_buf["wheel_names"]),
            "actions": torch.stack(traj_buf["actions"]).numpy(),
            "joint_pos": torch.stack(traj_buf["joint_pos"]).numpy(),
            "joint_vel": torch.stack(traj_buf["joint_vel"]).numpy(),
            "root_pos_w": torch.stack(traj_buf["root_pos_w"]).numpy(),
            "root_quat_w": torch.stack(traj_buf["root_quat_w"]).numpy(),
            "root_lin_vel_w": torch.stack(traj_buf["root_lin_vel_w"]).numpy(),
            "root_ang_vel_w": torch.stack(traj_buf["root_ang_vel_w"]).numpy(),
            "projected_gravity_b": torch.stack(traj_buf["projected_gravity_b"]).numpy(),
            "wheel_fz": torch.stack(traj_buf["wheel_fz"]).numpy(),
            "done": torch.stack(traj_buf["done"]).numpy(),
        }
        np.savez_compressed(out, **payload)
        print(f"[INFO] Saved trajectory ({payload['actions'].shape[0]} steps) → {out}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
