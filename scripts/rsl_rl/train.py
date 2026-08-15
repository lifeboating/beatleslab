# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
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

import gymnasium as gym
import copy
import math
import os
import torch
from datetime import datetime

from tensordict import TensorDict

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import beatleslab.tasks  # noqa: F401
from beatleslab.tasks.locomotion.velocity.config.beatles.multi_skill_env_cfg import (
    _STAND_TRACK_REWARD_TERMS,
    _STAND_TRACK_TERMINATION_TERMS,
)

# Console/TB Episode_Reward whitelist for StandTrack recovery.
_RECOVERY_LOG_REWARD_TERMS = _STAND_TRACK_REWARD_TERMS
_RECOVERY_TRAIN_TERMINATION_TERMS = _STAND_TRACK_TERMINATION_TERMS

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _patch_finite_rewards(env) -> None:
    """Guard reward sums against NaN/Inf from unstable physics or diverged policies."""
    unwrapped = env.unwrapped
    while hasattr(unwrapped, "env"):
        unwrapped = unwrapped.env
    reward_manager = unwrapped.reward_manager
    warned_terms: set[str] = set()

    def safe_compute(dt: float) -> torch.Tensor:
        reward_manager._reward_buf[:] = 0.0
        for name, term_cfg in zip(reward_manager._term_names, reward_manager._term_cfgs):
            if term_cfg.weight == 0.0:
                continue
            value = term_cfg.func(reward_manager._env, **term_cfg.params) * term_cfg.weight * dt
            if torch.isnan(value).any() or torch.isinf(value).any():
                if name not in warned_terms:
                    bad = int(torch.isnan(value).sum().item() + torch.isinf(value).sum().item())
                    print(f"[WARN] NaN/Inf in reward term '{name}' ({bad} envs); zeroing for this step.")
                    warned_terms.add(name)
                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            reward_manager._reward_buf += value
            reward_manager._episode_sums[name] += value
            reward_manager._step_reward[:, reward_manager._term_names.index(name)] = value / dt
        return reward_manager._reward_buf

    reward_manager.compute = safe_compute  # type: ignore[method-assign]


def _filter_recovery_log_extras(extras: dict) -> dict:
    """Keep only recovery train reward/termination metrics in tensorboard/console logs."""
    filtered: dict = {}
    for key, value in extras.items():
        if key.startswith("Episode_Reward/"):
            term = key.removeprefix("Episode_Reward/")
            if term in _RECOVERY_LOG_REWARD_TERMS:
                filtered[key] = value
        elif key.startswith("Episode_Termination/"):
            term = key.removeprefix("Episode_Termination/")
            if term in _RECOVERY_TRAIN_TERMINATION_TERMS:
                filtered[key] = value
        elif key == "Metrics/skill/active_recovery":
            filtered[key] = value
    return filtered


def _patch_recovery_logging(env) -> None:
    """Drop locomotion / legacy reward & metric lines from recovery training logs."""
    unwrapped = env.unwrapped
    while hasattr(unwrapped, "env"):
        unwrapped = unwrapped.env

    reward_manager = unwrapped.reward_manager
    orig_reward_reset = reward_manager.reset

    def filtered_reward_reset(env_ids=None):
        return _filter_recovery_log_extras(orig_reward_reset(env_ids))

    reward_manager.reset = filtered_reward_reset  # type: ignore[method-assign]

    term_manager = unwrapped.termination_manager
    orig_term_reset = term_manager.reset

    def filtered_term_reset(env_ids=None):
        return _filter_recovery_log_extras(orig_term_reset(env_ids))

    term_manager.reset = filtered_term_reset  # type: ignore[method-assign]

    cmd_manager = unwrapped.command_manager
    orig_cmd_reset = cmd_manager.reset

    def filtered_cmd_reset(env_ids=None):
        return _filter_recovery_log_extras(orig_cmd_reset(env_ids))

    cmd_manager.reset = filtered_cmd_reset  # type: ignore[method-assign]


def _patch_finite_observations(env_wrapper: RslRlVecEnvWrapper) -> None:
    """Reset envs with blown-up physics instead of crashing RSL-RL's NaN check."""
    unwrapped = env_wrapper.unwrapped
    while hasattr(unwrapped, "env"):
        unwrapped = unwrapped.env
    orig_step = env_wrapper.step
    orig_get_obs = env_wrapper.get_observations
    warned = False

    def _bad_physics_mask() -> torch.Tensor:
        bad = torch.zeros(env_wrapper.num_envs, dtype=torch.bool, device=env_wrapper.device)
        robot = unwrapped.scene["robot"]
        for tensor in (
            robot.data.root_lin_vel_w,
            robot.data.root_ang_vel_w,
            robot.data.root_quat_w,
            robot.data.root_pos_w,
        ):
            bad |= ~torch.isfinite(tensor).all(dim=-1)
        return bad

    def _bad_env_mask(obs: TensorDict) -> torch.Tensor:
        bad = _bad_physics_mask()
        for key, tensor in obs.items():
            if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
                bad |= ~torch.isfinite(tensor).all(dim=-1)
        return bad

    def _sanitize_obs_dict(obs_dict: dict) -> dict:
        clean = {}
        for key, value in obs_dict.items():
            if isinstance(value, torch.Tensor):
                clean[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                clean[key] = value
        return clean

    def _reset_bad_envs(obs: TensorDict) -> TensorDict:
        nonlocal warned
        bad = _bad_env_mask(obs)
        if not bad.any():
            return obs
        if not warned:
            print(f"[WARN] Non-finite obs/physics in {int(bad.sum())} env(s); resetting those envs.")
            warned = True
        env_ids = bad.nonzero(as_tuple=False).squeeze(-1)
        unwrapped._reset_idx(env_ids)
        # Mid-episode emergency resets must not pollute Episode_Reward/* logs.
        unwrapped.extras.pop("log", None)
        unwrapped.sim.forward()
        obs_dict = _sanitize_obs_dict(unwrapped.observation_manager.compute())
        return TensorDict(obs_dict, batch_size=[env_wrapper.num_envs])

    def safe_step(actions: torch.Tensor):
        obs, rew, dones, extras = orig_step(actions)
        obs = _reset_bad_envs(obs)
        rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, rew, dones, extras

    def safe_get_observations() -> TensorDict:
        return _reset_bad_envs(orig_get_obs())

    env_wrapper.step = safe_step  # type: ignore[method-assign]
    env_wrapper.get_observations = safe_get_observations  # type: ignore[method-assign]


def _module_is_finite(module) -> bool:
    return all(torch.isfinite(p).all() for p in module.parameters())


def _reset_optimizer_state(optimizer) -> None:
    """Drop Adam momentum; keeps current param values."""
    for state in optimizer.state.values():
        state.clear()


def _ppo_losses_are_finite(loss_dict) -> bool:
    """Accept dict (rsl-rl >= 4) or tuple (legacy) loss returns."""
    if isinstance(loss_dict, dict):
        keys = ("value", "surrogate", "entropy")
        vals = [loss_dict[k] for k in keys if k in loss_dict]
    else:
        vals = list(loss_dict[:3])
    return all(
        x is not None and isinstance(x, (int, float)) and math.isfinite(x)
        for x in vals
    )


def _patch_ppo_numerical_stability(
    runner,
    *,
    max_abs_return: float = 250.0,
    actor_backup: dict | None = None,
    max_consecutive_skips: int = 12,
    freeze_std: bool = False,
    std_min: float = 0.08,
    std_max: float = 0.6,
) -> None:
    """Clip returns and guard actor/critic against NaN blow-ups after reward reshaping."""
    alg = runner.alg
    orig_compute_returns = alg.compute_returns
    orig_act = alg.act
    orig_update = alg.update
    consecutive_skips = 0
    # Rolling last-good snapshot (updated after each successful PPO step).
    last_good: dict[str, dict | None] = {
        "actor": copy.deepcopy(actor_backup) if actor_backup is not None else None,
        "critic": None,
    }

    def _sanitize() -> None:
        _sanitize_rl_modules(alg._raw_actor, alg._raw_critic, std_min=std_min, std_max=std_max)

    def _guard_actor_std() -> None:
        if freeze_std:
            _freeze_actor_std(alg._raw_actor)
        else:
            _sanitize()

    def _restore_last_good(*, reset_std: bool = False) -> None:
        if last_good["actor"] is not None:
            print("[WARN] Restoring actor/critic from last-good training snapshot.")
            alg._raw_actor.load_state_dict(last_good["actor"])
            if last_good["critic"] is not None:
                alg._raw_critic.load_state_dict(last_good["critic"])
            _reset_optimizer_state(alg.optimizer)
        _sanitize()
        if reset_std:
            _reset_actor_std(alg._raw_actor, fallback=max(0.5 * (std_min + std_max), std_min))
        _guard_actor_std()

    def safe_compute_returns(obs):
        st = alg.storage
        st.rewards = torch.nan_to_num(st.rewards, nan=0.0, posinf=0.0, neginf=0.0)
        st.rewards.clamp_(-max_abs_return, max_abs_return)
        st.values = torch.nan_to_num(st.values, nan=0.0, posinf=max_abs_return, neginf=-max_abs_return)
        orig_compute_returns(obs)
        st.returns = torch.nan_to_num(st.returns, nan=0.0, posinf=max_abs_return, neginf=-max_abs_return)
        st.returns.clamp_(-max_abs_return, max_abs_return)
        st.advantages = torch.nan_to_num(st.returns - st.values, nan=0.0, posinf=max_abs_return, neginf=-max_abs_return)
        if not alg.normalize_advantage_per_mini_batch:
            adv_std = st.advantages.std()
            if not torch.isfinite(adv_std) or adv_std < 1e-8:
                st.advantages.zero_()
            else:
                st.advantages = (st.advantages - st.advantages.mean()) / (adv_std + 1e-8)

    def safe_act(obs):
        _sanitize()
        _guard_actor_std()
        if not _module_is_finite(alg._raw_actor):
            _restore_last_good()
        return orig_act(obs)

    def safe_update():
        nonlocal consecutive_skips
        loss_dict = {"value": 0.0, "surrogate": 0.0, "entropy": 0.0}
        skip = False
        std_error = False
        _sanitize()
        _guard_actor_std()

        if not torch.isfinite(alg.storage.rewards).all():
            print("[WARN] Non-finite rollout rewards; skipping PPO update.")
            skip = True
        elif not _module_is_finite(alg._raw_actor) or not _module_is_finite(alg._raw_critic):
            print("[WARN] Non-finite actor/critic params; skipping PPO update.")
            skip = True
        else:
            try:
                loss_dict = orig_update()
                if not _ppo_losses_are_finite(loss_dict):
                    print(f"[WARN] Non-finite PPO loss {loss_dict}; restoring last-good snapshot.")
                    if last_good["actor"] is not None:
                        _restore_last_good()
                else:
                    consecutive_skips = 0
                    last_good["actor"] = copy.deepcopy(alg._raw_actor.state_dict())
                    last_good["critic"] = copy.deepcopy(alg._raw_critic.state_dict())
            except RuntimeError as exc:
                if "std >=" not in str(exc) and "normal expects" not in str(exc):
                    raise
                std_error = True
                skip = True
                print(f"[WARN] PPO update failed ({exc}); restoring last-good snapshot.")

        if skip:
            consecutive_skips += 1
            if std_error or not _module_is_finite(alg._raw_actor) or not _module_is_finite(alg._raw_critic):
                _restore_last_good(reset_std=std_error)
            else:
                _sanitize()
            if alg.storage.step > 0:
                alg.storage.clear()
            if consecutive_skips >= max_consecutive_skips:
                raise RuntimeError(
                    f"PPO update failed {consecutive_skips} times in a row (rollout or optimizer error). "
                    "Check logs for NaN rewards/physics; restart from latest model_*.pt if needed."
                )
        else:
            _sanitize()
            _guard_actor_std()
        return loss_dict

    alg.compute_returns = safe_compute_returns
    alg.act = safe_act
    alg.update = safe_update


def _sanitize_rl_modules(
    actor,
    critic,
    *,
    std_min: float = 0.08,
    std_max: float = 0.6,
) -> None:
    """Reset non-finite weights and keep exploration std in a valid range."""
    for module in (actor, critic):
        for param in module.parameters():
            if not torch.isfinite(param).all():
                torch.nan_to_num_(param.data, nan=0.0, posinf=1.0, neginf=-1.0)
    dist = getattr(actor, "distribution", None)
    if dist is None:
        return
    log_min = float(torch.log(torch.tensor(max(std_min, 1e-6))))
    log_max = float(torch.log(torch.tensor(max(std_max, std_min + 1e-6))))
    with torch.no_grad():
        if hasattr(dist, "log_std_param"):
            torch.nan_to_num_(dist.log_std_param.data, nan=0.5 * (log_min + log_max), posinf=log_max, neginf=log_min)
            dist.log_std_param.data.clamp_(log_min, log_max)
        elif hasattr(dist, "std_param"):
            mid = 0.5 * (std_min + std_max)
            torch.nan_to_num_(dist.std_param.data, nan=mid, posinf=std_max, neginf=std_min)
            dist.std_param.data.clamp_(std_min, std_max)


def _freeze_actor_std(actor) -> None:
    """Stop PPO from learning exploration std (prevents std NaN under large value loss)."""
    dist = getattr(actor, "distribution", None)
    if dist is None:
        return
    with torch.no_grad():
        if hasattr(dist, "log_std_param"):
            torch.nan_to_num_(dist.log_std_param.data, nan=-0.8, posinf=0.2, neginf=-2.0)
            dist.log_std_param.data.clamp_(-2.0, 0.2)
        elif hasattr(dist, "std_param"):
            torch.nan_to_num_(dist.std_param.data, nan=0.45, posinf=0.9, neginf=0.08)
            dist.std_param.data.clamp_(0.08, 0.9)
    for param in dist.parameters():
        param.requires_grad_(False)


def _reset_actor_std(actor, *, fallback: float = 0.45) -> None:
    """Hard-reset exploration std after a corrupted PPO step."""
    dist = getattr(actor, "distribution", None)
    if dist is None:
        return
    with torch.no_grad():
        if hasattr(dist, "log_std_param"):
            dist.log_std_param.data.fill_(float(torch.log(torch.tensor(fallback))))
        elif hasattr(dist, "std_param"):
            dist.std_param.data.fill_(fallback)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # migrate deprecated policy config to actor/critic for rsl-rl >= 4.0.0
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    _patch_finite_rewards(env)
    if "Recovery" in (args_cli.task or ""):
        _patch_recovery_logging(env)
        reward_mgr = env.unwrapped.reward_manager
        active = sorted(
            name for name in reward_mgr.active_terms if name.startswith("recovery_")
        )
        print("[INFO] Recovery reward terms ({}): {}".format(len(active), ", ".join(active)))
        term_mgr = env.unwrapped.termination_manager
        done_terms = sorted(term_mgr.active_terms)
        print("[INFO] Terminations: {}".format(", ".join(done_terms)))

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    _patch_finite_observations(env)

    # create runner from rsl-rl
    agent_dict = agent_cfg.to_dict()

    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_dict, log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_dict, log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    actor_backup: dict | None = None
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        if args_cli.load_actor_only:
            load_cfg = {"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False}
            print("[INFO]: --load_actor_only: loading actor only; critic and optimizer reinitialized.")
            runner.load(resume_path, load_cfg=load_cfg)
        else:
            runner.load(resume_path)
        actor_backup = copy.deepcopy(runner.alg._raw_actor.state_dict())
        if args_cli.reset_optimizer:
            _reset_optimizer_state(runner.alg.optimizer)
            print("[INFO]: --reset_optimizer: cleared optimizer momentum.")
    is_resume = agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation"
    is_recovery = "Recovery" in (args_cli.task or "")
    # Recovery needs sustained action noise; do not freeze std on resume.
    if is_recovery:
        explore_std_min, explore_std_max = 0.45, 1.0
    else:
        explore_std_min, explore_std_max = 0.08, 0.6
    _patch_ppo_numerical_stability(
        runner,
        actor_backup=actor_backup,
        max_abs_return=60.0,
        freeze_std=is_resume and not is_recovery,
        std_min=explore_std_min,
        std_max=explore_std_max,
    )
    if is_resume and not is_recovery:
        _freeze_actor_std(runner.alg._raw_actor)
        print("[INFO] Actor exploration std frozen for numerical stability (resume mode).")
    elif is_recovery:
        _sanitize_rl_modules(
            runner.alg._raw_actor,
            runner.alg._raw_critic,
            std_min=explore_std_min,
            std_max=explore_std_max,
        )
        print(
            f"[INFO] Recovery exploration: entropy_coef={agent_cfg.algorithm.entropy_coef}, "
            f"std clamp=[{explore_std_min}, {explore_std_max}] (trainable)."
        )
    else:
        print("[INFO] Fresh training: actor std left trainable for exploration.")

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=is_resume,
    )

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
