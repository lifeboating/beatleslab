#!/usr/bin/env python3
"""Hold the StandTrack crouch target in Isaac Lab so you can inspect it.

The previous screenshot tipped because the floating base was free for a sim step.
This version re-pins root + joints every step.

Example (with GUI)::

    cd /home/cui/Projects/beatleslab
    python scripts/show_stand_pose.py --task Beatles-Arm-Flat-Play --num_envs 1
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hold DEFAULT_STAND / RECOVERY_CROUCH pose.")
parser.add_argument("--task", type=str, default="Beatles-Arm-Flat-Play")
parser.add_argument("--num_envs", type=int, default=1)
# Do not name this --height: AppLauncher reserves that for window size (int).
parser.add_argument(
    "--root_height",
    type=float,
    default=None,
    help="Root height above env origin (default: DEFAULT_STAND_ROOT_HEIGHT).",
)
parser.add_argument("--pose", type=str, default="crouch", choices=["crouch", "old_default", "bad_crouch"])
parser.add_argument("--hip_r", type=float, default=None, help="Override HipR (HipL=-HipR).")
parser.add_argument("--knee_r", type=float, default=None, help="Override KneeR (KneeL=-KneeR).")
parser.add_argument("--max_steps", type=int, default=0, help="Exit after N steps (0 = run until closed).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils import parse_env_cfg

import beatleslab.tasks  # noqa: F401
from beatleslab.tasks.locomotion.velocity.mdp.recovery_poses import (
    DEFAULT_STAND_ROOT_HEIGHT,
    RECOVERY_CROUCH_JOINT_POS,
)

_OLD_DEFAULT = {"HipR": -1.0, "KneeR": 1.20, "HipL": 1.0, "KneeL": -1.20}
# Previous mistaken target (URDF schematic); keeps wheels through the floor on this USD.
_BAD_CROUCH = {"HipR": -1.55, "KneeR": 2.05, "HipL": 1.55, "KneeL": -2.05}

# Isaac-calibrated (wheel_z≈0.09, wheel_x≈0). Height and joints must be paired.
_CALIBRATED_STAND = {
    0.50: (-0.80, 1.10),
    0.40: (-0.48, 0.42),
}


def _mirrored_legs(hip_r: float, knee_r: float) -> dict[str, float]:
    return {"HipR": hip_r, "KneeR": knee_r, "HipL": -hip_r, "KneeL": -knee_r}


def _crouch_for_height(root_height: float) -> dict[str, float]:
    """Pick nearest calibrated (HipR, KneeR) for this root height."""
    h_ref, (hip, knee) = min(_CALIBRATED_STAND.items(), key=lambda kv: abs(kv[0] - root_height))
    if abs(h_ref - root_height) > 0.02:
        print(
            f"[WARN] No exact calibration for z={root_height:.3f}; "
            f"using joints from z={h_ref:.2f} (HipR={hip:+.2f}, KneeR={knee:+.2f}). "
            f"Wheels may penetrate — re-run calibrate_stand_pose.py."
        )
    else:
        print(f"[INFO] Using calibrated stand for z={h_ref:.2f}: HipR={hip:+.2f}, KneeR={knee:+.2f}")
    return _mirrored_legs(hip, knee)


def _apply_pose(env, joint_targets: dict[str, float], height: float) -> None:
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
    for name, val in joint_targets.items():
        jids = robot.find_joints(name)[0]
        q[:, jids] = float(val)
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)


def _wheel_heights(env) -> tuple[float, float]:
    robot = env.unwrapped.scene["robot"]
    origin_z = env.unwrapped.scene.env_origins[0, 2].item()
    # body names differ slightly across assets; try common ones
    for names in (
        ("right_wheel_link", "left_wheel_link"),
        ("WheelR", "WheelL"),
        ("wheel_right", "wheel_left"),
    ):
        try:
            ids = [robot.find_bodies(n)[0][0] for n in names]
            z = robot.data.body_pos_w[0, ids, 2] - origin_z
            return float(z[0].item()), float(z[1].item())
        except Exception:
            continue
    return float("nan"), float("nan")


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.scene.robot.actuators["Hip"].stiffness = 300.0
    env_cfg.scene.robot.actuators["Hip"].damping = 20.0
    env_cfg.scene.robot.actuators["Knee"].stiffness = 350.0
    env_cfg.scene.robot.actuators["Knee"].damping = 20.0
    env_cfg.scene.robot.actuators["Hub"].damping = 8.0
    if "Arm" in env_cfg.scene.robot.actuators:
        env_cfg.scene.robot.actuators["Arm"].stiffness = 120.0

    env_cfg.terminations.base_contact = None
    env_cfg.events.physics_material = None
    env_cfg.events.add_base_mass = None
    if getattr(env_cfg.events, "push_robot", None) is not None:
        env_cfg.events.push_robot = None
    # Avoid random joint/base resets fighting the hold pose.
    if getattr(env_cfg.events, "reset_robot_joints", None) is not None:
        env_cfg.events.reset_robot_joints = None
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    root_height = (
        float(DEFAULT_STAND_ROOT_HEIGHT) if args_cli.root_height is None else float(args_cli.root_height)
    )
    if args_cli.hip_r is not None or args_cli.knee_r is not None:
        hip = float(args_cli.hip_r) if args_cli.hip_r is not None else float(RECOVERY_CROUCH_JOINT_POS["HipR"])
        knee = float(args_cli.knee_r) if args_cli.knee_r is not None else float(RECOVERY_CROUCH_JOINT_POS["KneeR"])
        targets = _mirrored_legs(hip, knee)
        print("[INFO] Using CLI hip/knee overrides.")
    elif args_cli.pose == "crouch":
        # Pair joints with height — do NOT keep ±0.80/±1.10 when z=0.40.
        targets = _crouch_for_height(root_height)
    elif args_cli.pose == "old_default":
        targets = dict(_OLD_DEFAULT)
    else:
        targets = dict(_BAD_CROUCH)

    print("[INFO] Holding pose:", args_cli.pose)
    for k, v in targets.items():
        print(f"  {k} = {v:+.3f} rad  ({v * 57.2958:+.1f} deg)")
    print(f"[INFO] Root height pin: {root_height:.3f} m (re-applied every step)")
    print("[INFO] Expect wheelZ R/L ≈ +0.09. Logged Hip/Knee are measured after step.")
    # Critical: action=0 means "hold default_joint_pos". If default is still ±0.80/±1.10,
    # PD fights the pinned pose and measured angles drift (e.g. -0.40 → -0.48).
    env_cfg.scene.robot.init_state.pos = (0.0, 0.0, root_height)
    env_cfg.scene.robot.init_state.joint_pos = {
        **dict(env_cfg.scene.robot.init_state.joint_pos),
        **targets,
    }

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    _apply_pose(env, targets, root_height)

    step = 0
    while simulation_app.is_running():
        with torch.inference_mode():
            _apply_pose(env, targets, root_height)
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            env.step(actions)
            if step in {0, 1, 50, 100, 200}:
                robot = env.unwrapped.scene["robot"]
                names = list(robot.data.joint_names)
                h = (robot.data.root_pos_w[0, 2] - env.unwrapped.scene.env_origins[0, 2]).item()
                _, pitch, _ = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[0:1])
                pitch_deg = float(pitch[0].item()) * 57.2958
                vals = {n: robot.data.joint_pos[0, names.index(n)].item() for n in targets}
                wr, wl = _wheel_heights(env)
                print(
                    f"[step {step:4d}] h={h:.3f} pitch={pitch_deg:+.1f}deg "
                    f"wheelZ R/L={wr:.3f}/{wl:.3f} | "
                    + " ".join(f"{k}={v:+.2f}" for k, v in vals.items())
                    + "  (cmd "
                    + " ".join(f"{k}={targets[k]:+.2f}" for k in ("HipR", "KneeR"))
                    + ")"
                )
            step += 1
            if args_cli.max_steps > 0 and step >= int(args_cli.max_steps):
                break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
