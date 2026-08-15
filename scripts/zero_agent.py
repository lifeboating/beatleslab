# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Run an environment with zero actions to inspect the default robot pose."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Zero action agent for beatleslab environments.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--task", type=str, default="Beatles-Arm-Flat-Play", help="Gym task name.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import parse_env_cfg

import beatleslab.tasks  # noqa: F401


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    # pose inspection only: very stiff legs lock the default crouch shape
    env_cfg.scene.robot.actuators["Hip"].stiffness = 150.0
    env_cfg.scene.robot.actuators["Hip"].damping = 6.0
    env_cfg.scene.robot.actuators["Knee"].stiffness = 200.0
    env_cfg.scene.robot.actuators["Knee"].damping = 6.0
    env_cfg.scene.robot.actuators["Hub"].damping = 3.0
    env_cfg.scene.robot.actuators["Arm"].stiffness = 80.0

    env_cfg.terminations.base_contact = None
    if env_cfg.events.reset_robot_joints is not None:
        env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    reset_base = env_cfg.events.reset_base
    if reset_base is not None:
        rb_params = reset_base.params
        zero_vel = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        if "velocity_range" in rb_params:
            rb_params["velocity_range"] = zero_vel
        if "recovery_velocity_range" in rb_params:
            rb_params["recovery_velocity_range"] = zero_vel
        if "locomotion_velocity_range" in rb_params:
            rb_params["locomotion_velocity_range"] = zero_vel
    env_cfg.events.physics_material = None
    env_cfg.events.add_base_mass = None
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    print("[INFO] Stiff mode — look at step 0 pose in the viewport, NOT the fallen shape later.")
    print("[INFO] Training uses softer gains; policy will actively balance while crouched.")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()

    step = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            env.step(actions)
            if step in {0, 50, 100, 200, 500}:
                robot = env.unwrapped.scene["robot"]
                height = robot.data.root_pos_w[0, 2] - env.unwrapped.scene.env_origins[0, 2]
                pitch_tilt = robot.data.projected_gravity_b[0, :2].norm().item()
                names = robot.data.joint_names
                knee_r = robot.data.joint_pos[0, names.index("KneeR")].item()
                knee_l = robot.data.joint_pos[0, names.index("KneeL")].item()
                hip_r = robot.data.joint_pos[0, names.index("HipR")].item()
                hip_l = robot.data.joint_pos[0, names.index("HipL")].item()
                _, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
                pitch_deg = pitch[0].item() * 57.2958
                print(
                    f"[pose @ step {step:4d}] height={height:.3f} m, tilt={pitch_tilt:.3f}, "
                    f"pitch={pitch_deg:.1f}° | "
                    f"KneeR={knee_r:.2f} KneeL={knee_l:.2f} HipR={hip_r:.2f} HipL={hip_l:.2f}"
                )
            step += 1

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
