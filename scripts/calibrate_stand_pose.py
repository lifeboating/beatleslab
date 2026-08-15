#!/usr/bin/env python3
"""Calibrate DEFAULT_STAND from Isaac body FK (not offline URDF).

Pins root pitch=0 at a fixed height, sweeps HipR/KneeR (mirrored left), and
reports poses whose wheels sit near ground with wheels under the base.

Example::

    cd /home/cui/Projects/beatleslab
    python scripts/calibrate_stand_pose.py --task Beatles-Arm-Flat-Play --num_envs 1 --headless
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Sweep Hip/Knee to calibrate stand pose in Isaac.")
parser.add_argument("--task", type=str, default="Beatles-Arm-Flat-Play")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--root_height", type=float, default=0.32)
parser.add_argument("--wheel_target_z", type=float, default=0.09, help="Desired wheel body height (≈radius).")
parser.add_argument("--dump_bodies", action="store_true", help="Dump all body z at current crouch once.")
parser.add_argument("--out", type=str, default="/tmp/stand_pose_calibrate.txt", help="Results file.")
parser.add_argument("--hip_step", type=float, default=0.10)
parser.add_argument("--knee_step", type=float, default=0.10)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import parse_env_cfg

import beatleslab.tasks  # noqa: F401
from beatleslab.tasks.locomotion.velocity.mdp.recovery_poses import RECOVERY_CROUCH_JOINT_POS


def _apply_pose(env, hip_r: float, knee_r: float, height: float) -> None:
    robot = env.unwrapped.scene["robot"]
    n = env.unwrapped.scene.num_envs
    device = robot.device
    env_ids = torch.arange(n, device=device)

    origins = env.unwrapped.scene.env_origins[env_ids]
    pos = origins.clone()
    pos[:, 2] += float(height)
    quat = math_utils.quat_from_euler_xyz(
        torch.zeros(n, device=device),
        torch.zeros(n, device=device),
        torch.zeros(n, device=device),
    )
    robot.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=device), env_ids=env_ids)

    q = robot.data.default_joint_pos[env_ids].clone()
    qd = torch.zeros_like(q)
    targets = {
        "HipR": hip_r,
        "KneeR": knee_r,
        "HipL": -hip_r,
        "KneeL": -knee_r,
        "HubR": 0.0,
        "HubL": 0.0,
    }
    for name, val in targets.items():
        jids = robot.find_joints(name)[0]
        q[:, jids] = float(val)
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)


def _measure(env) -> dict[str, float]:
    robot = env.unwrapped.scene["robot"]
    origin = env.unwrapped.scene.env_origins[0]
    root = robot.data.root_pos_w[0] - origin
    _, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])

    body_names = list(robot.data.body_names)
    out: dict[str, float] = {
        "root_z": float(root[2].item()),
        "root_x": float(root[0].item()),
        "pitch_deg": float(pitch[0].item()) * 57.2958,
    }
    for key in (
        "right_wheel_link",
        "left_wheel_link",
        "right_knee_link",
        "left_knee_link",
        "right_hip_link",
        "left_hip_link",
        "base_link",
        "WheelR",
        "WheelL",
    ):
        if key in body_names:
            bid = body_names.index(key)
            p = robot.data.body_pos_w[0, bid] - origin
            out[f"{key}_x"] = float(p[0].item())
            out[f"{key}_y"] = float(p[1].item())
            out[f"{key}_z"] = float(p[2].item())
    return out


def _log(msg: str, fh) -> None:
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def main():
    out_path = args_cli.out
    fh = open(out_path, "w", encoding="utf-8")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.scene.robot.actuators["Hip"].stiffness = 400.0
    env_cfg.scene.robot.actuators["Hip"].damping = 40.0
    env_cfg.scene.robot.actuators["Knee"].stiffness = 400.0
    env_cfg.scene.robot.actuators["Knee"].damping = 40.0
    env_cfg.scene.robot.actuators["Hub"].damping = 8.0
    if "Arm" in env_cfg.scene.robot.actuators:
        env_cfg.scene.robot.actuators["Arm"].stiffness = 120.0

    env_cfg.terminations.base_contact = None
    env_cfg.events.physics_material = None
    env_cfg.events.add_base_mass = None
    if getattr(env_cfg.events, "push_robot", None) is not None:
        env_cfg.events.push_robot = None
    if getattr(env_cfg.events, "reset_robot_joints", None) is not None:
        env_cfg.events.reset_robot_joints = None
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]
    sim = env.unwrapped.sim
    _log(f"[INFO] writing results to {out_path}", fh)
    _log(f"[INFO] body_names: {list(robot.data.body_names)}", fh)
    _log(f"[INFO] joint_names: {list(robot.data.joint_names)}", fh)

    # Settle one known pose and dump (FK via sim.forward, no long physics settle).
    hip0 = float(RECOVERY_CROUCH_JOINT_POS["HipR"])
    knee0 = float(RECOVERY_CROUCH_JOINT_POS["KneeR"])
    with torch.inference_mode():
        _apply_pose(env, hip0, knee0, args_cli.root_height)
        robot.write_data_to_sim()
        sim.forward()
        env.unwrapped.scene.update(dt=0.0)
        m = _measure(env)
        _log(
            f"[INFO] current crouch HipR={hip0:+.3f} KneeR={knee0:+.3f} @ h={args_cli.root_height:.3f}",
            fh,
        )
        for k in sorted(m):
            _log(f"  {k}={m[k]:+.4f}", fh)
        if args_cli.dump_bodies:
            origin = env.unwrapped.scene.env_origins[0]
            for i, name in enumerate(robot.data.body_names):
                p = robot.data.body_pos_w[0, i] - origin
                _log(f"  BODY {name}: xyz=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})", fh)

    zt = float(args_cli.wheel_target_z)
    hs = float(args_cli.hip_step)
    ks = float(args_cli.knee_step)
    candidates: list[tuple[float, float, float, dict[str, float]]] = []
    hips = []
    h = -math.pi
    while h <= 1e-9:
        hips.append(round(h, 4))
        h += hs
    knees = []
    k = 0.0
    while k <= math.pi + 1e-9:
        knees.append(round(k, 4))
        k += ks
    _log(f"[INFO] sweeping {len(hips)} x {len(knees)} = {len(hips)*len(knees)} poses ...", fh)
    with torch.inference_mode():
        for i, hip in enumerate(hips):
            for knee in knees:
                _apply_pose(env, hip, knee, args_cli.root_height)
                robot.write_data_to_sim()
                sim.forward()
                env.unwrapped.scene.update(dt=0.0)
                m = _measure(env)
                wr = m.get("right_wheel_link_z", m.get("WheelR_z", float("nan")))
                wl = m.get("left_wheel_link_z", m.get("WheelL_z", float("nan")))
                xr = m.get("right_wheel_link_x", m.get("WheelR_x", 0.0))
                xl = m.get("left_wheel_link_x", m.get("WheelL_x", 0.0))
                if math.isnan(wr) or math.isnan(wl):
                    continue
                cost = (
                    abs(wr - zt)
                    + abs(wl - zt)
                    + 0.5 * abs(wr - wl)
                    + 0.35 * (abs(xr) + abs(xl))
                    + 0.02 * abs(abs(hip) - 1.2)
                )
                candidates.append((cost, hip, knee, m))
            if (i + 1) % 5 == 0:
                _log(f"[INFO] progress hip {i+1}/{len(hips)} best_so_far={min(c[0] for c in candidates):.3f}", fh)

    candidates.sort(key=lambda t: t[0])
    _log("\n[TOP 15] lowest cost (wheel_z≈target, under base):", fh)
    for cost, hip, knee, m in candidates[:15]:
        wr = m.get("right_wheel_link_z", m.get("WheelR_z", float("nan")))
        wl = m.get("left_wheel_link_z", m.get("WheelL_z", float("nan")))
        xr = m.get("right_wheel_link_x", m.get("WheelR_x", float("nan")))
        _log(
            f"  cost={cost:.3f} HipR={hip:+.2f} KneeR={knee:+.2f} "
            f"wheelZ R/L={wr:+.3f}/{wl:+.3f} wheelX_R={xr:+.3f} pitch={m['pitch_deg']:+.1f}",
            fh,
        )

    best = candidates[0]
    _log(
        "\n[RECOMMEND] copy into recovery_poses.RECOVERY_CROUCH_JOINT_POS:\n"
        f'  {{"HipR": {best[1]:.3f}, "KneeR": {best[2]:.3f}, '
        f'"HipL": {-best[1]:.3f}, "KneeL": {-best[2]:.3f}}}',
        fh,
    )
    env.close()
    fh.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
