"""Utility helpers for N3PO (isaacgym-free port from tita_rl)."""

from __future__ import annotations

import copy
import os
import random

import numpy as np
import torch


def partial_checkpoint_load(pretrain_dict, model):
    model_dict = model.state_dict()
    pretrain_dict = {k: v for k, v in pretrain_dict.items() if k in model_dict}
    model_dict.update(pretrain_dict)
    model.load_state_dict(model_dict)
    return model


def move_to(obj, device):
    if isinstance(obj, dict):
        for key in obj:
            try:
                obj[key] = obj[key].to(device)
            except Exception:
                pass
        return obj
    raise TypeError("Invalid type for move_to")


def class_to_dict(obj) -> dict:
    if not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        val = getattr(obj, key)
        if callable(val):
            continue
        if hasattr(val, "__dict__") and not isinstance(val, (torch.Tensor, np.ndarray)):
            result[key] = class_to_dict(val)
        else:
            result[key] = val
    return result


def set_seed(seed: int):
    if seed == -1:
        seed = np.random.randint(0, 10000)
    print(f"Setting seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def hard_phase_schedualer(max_iters, phase1_end):
    act_shed = [True] * max_iters
    imi_shed = [True] * max_iters
    lag_shed = [False] * max_iters
    for i in range(max_iters):
        if i > phase1_end:
            act_shed[i] = False
            imi_shed[i] = False
    return act_shed, imi_shed, lag_shed


def split_and_pad_trajectories(tensor, dones):
    dones = dones.clone()
    dones[-1] = 1
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)
    done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0]))
    trajectory_lengths = done_indices[1:] - done_indices[:-1]
    trajectory_lengths_list = trajectory_lengths.tolist()
    trajectories = torch.split(tensor.transpose(1, 0).flatten(0, 1), trajectory_lengths_list)
    padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories)
    trajectory_masks = trajectory_lengths > torch.arange(0, tensor.shape[0], device=tensor.device).unsqueeze(1)
    return padded_trajectories, trajectory_masks


def unpad_trajectories(trajectories, masks):
    return trajectories.transpose(1, 0)[masks.transpose(1, 0)].view(
        -1, trajectories.shape[0], trajectories.shape[-1]
    ).transpose(1, 0)
