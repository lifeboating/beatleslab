o#!/usr/bin/env python3
"""Inspect the TRAIN reset spawn (not Play, no checkpoint).

Uses the training env cfg so you see the same initial distribution as
``python scripts/rsl_rl/train.py --task ...``. Zero actions — no policy.

Example::

    cd /home/cui/Projects/beatleslab
    python scripts/show_train_spawn.py --task Beatles-Arm-Recovery-StandTrack --num_envs 1
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Show training reset spawn pose (no policy).")
parser.add_argument("--task", type=str, default="Beatles-Arm-Recovery-StandTrack")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--hold_steps", type=int, default=120, help="Steps before next reset.")
parser.add_argument("--max_resets", type=int, default=0, help="Stop after N resets (0 = forever).")
parser.add_argument(
    "--pin_root",
    action="store_true",
    help="Re-pin root pose each step (belly stays put). Legs still free under gravity.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import parse_env_cfg

import beatleslab.tasks  # noqa: F401


def _log_spawn(env, reset_idx: int) -> None:
    robot = env.unwrapped.scene["robot"]
    origin = env.unwrapped.scene.env_origins[0]
    h = (robot.data.root_pos_w[0, 2] - origin[2]).item()
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
    names = list(robot.data.joint_names)
    legs = ["HipR", "KneeR", "HipL", "KneeL"]
    vals = {n: robot.data.joint_pos[0, names.index(n)].item() for n in legs if n in names}
    bn = list(robot.data.body_names)
    def _bz(name: str) -> float:
        return (robot.data.body_pos_w[0, bn.index(name), 2] - origin[2]).item() if name in bn else float("nan")

    base_z = _bz("base_link")
    knee_z = min(_bz("left_knee_link"), _bz("right_knee_link"))
    wheel_z = min(_bz("left_wheel_link"), _bz("right_wheel_link"))
    # Body-frame +X (nose): robust to random yaw.
    base_pos = robot.data.body_pos_w[0, bn.index("base_link")]
    wheel_pos = 0.5 * (
        robot.data.body_pos_w[0, bn.index("left_wheel_link")]
        + robot.data.body_pos_w[0, bn.index("right_wheel_link")]
    )
    # root quat is wxyz; body +X from yaw alone is enough at pitch≈0.
    yaw_v = float(yaw[0])
    fwd = torch.tensor([math.cos(yaw_v), math.sin(yaw_v), 0.0], device=robot.device)
    wheel_fwd = float(torch.dot(wheel_pos - base_pos, fwd))
    side = "FRONT" if wheel_fwd > 0.05 else ("BACK" if wheel_fwd < -0.05 else "MID")
    print(
        f"[reset {reset_idx:3d}] h={h:.3f} "
        f"rpy=({float(roll[0])*57.3:+.1f},{float(pitch[0])*57.3:+.1f},{float(yaw[0])*57.3:+.1f})deg "
        f"baseZ={base_z:+.3f} kneeZ={knee_z:+.3f} wheelZ={wheel_z:+.3f} "
        f"wheelFwd={wheel_fwd:+.3f}({side}) | "
        + " ".join(f"{k}={v:+.2f}" for k, v in vals.items()),
        flush=True,
    )


def main():
    # TRAIN entry (not *-Play*): flat-belly spawn with train noise + random legs.
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.terminations.base_contact = None
    # Avoid episode timeout forcing resets on its own schedule.
    if getattr(env_cfg.terminations, "time_out", None) is not None:
        env_cfg.terminations.time_out = None
    env_cfg.events.physics_material = None
    env_cfg.events.add_base_mass = None
    if getattr(env_cfg.events, "push_robot", None) is not None:
        env_cfg.events.push_robot = None
    if getattr(env_cfg.commands, "base_velocity", None) is not None:
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    print(f"[INFO] TRAIN spawn viewer — task={args_cli.task}")
    print("[INFO] No checkpoint. Legs free under gravity after spawn (not re-pinned).")
    if args_cli.pin_root:
        print("[INFO] Root re-pinned each step so belly stays flat while legs fall.")
    print(f"[INFO] Resets every {args_cli.hold_steps} steps.")

    # Passive hip/knee in the viewer so action=0 does not PD-hold legs — gravity wins.
    env_cfg.scene.robot.actuators["Hip"].stiffness = 0.0
    env_cfg.scene.robot.actuators["Hip"].damping = 0.15
    env_cfg.scene.robot.actuators["Knee"].stiffness = 0.0
    env_cfg.scene.robot.actuators["Knee"].damping = 0.15

    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    obs, _ = env.reset()
    reset_idx = 0
    _log_spawn(env, reset_idx)
    spawn_root = robot.data.root_state_w[0:1, :7].clone()

    step = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            if args_cli.pin_root:
                ids = torch.arange(env.unwrapped.scene.num_envs, device=robot.device)
                robot.write_root_pose_to_sim(spawn_root.expand(len(ids), -1), env_ids=ids)
                robot.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=robot.device), env_ids=ids)
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            env.step(actions)
            step += 1
            if step % int(args_cli.hold_steps) == 0:
                env.reset()
                reset_idx += 1
                _log_spawn(env, reset_idx)
                spawn_root = robot.data.root_state_w[0:1, :7].clone()
                if args_cli.max_resets > 0 and reset_idx >= int(args_cli.max_resets):
                    break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
