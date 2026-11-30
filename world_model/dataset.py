import os

import numpy as np
import torch
import zarr

from diffusion_policy.dataset import (
    create_sample_indices,
    download_dataset,
    get_data_stats,
    normalize_data,
    unnormalize_data,
)

# action a[i] is sent from state s[i] and leads to s[i+1]
#
# |s|s|                             past states: 2
# | |a|a|a|a|a|a|a|a|               actions: 8
# | | |s|s|s|s|s|s|s|s|             predicted states: 8
N_PAST = 2
N_FUTURE = 8
SEQ_LEN = N_PAST + N_FUTURE

# state: [agent_x, agent_y, block_x, block_y, cos(angle), sin(angle)]
STATE_DIM = 6
ACTION_DIM = 2
COND_DIM = N_PAST * STATE_DIM + N_FUTURE * ACTION_DIM


def state5_to_state6(state):
    state = np.asarray(state, dtype=np.float32)
    angle = state[..., 4:5]
    return np.concatenate([state[..., :4], np.cos(angle), np.sin(angle)], axis=-1)


def state6_to_state5(state):
    state = np.asarray(state, dtype=np.float32)
    angle = np.arctan2(state[..., 5:6], state[..., 4:5])
    return np.concatenate([state[..., :4], angle], axis=-1)


def load_demos(path):
    root = zarr.open(path, "r")
    states = root["data"]["state"][:].astype(np.float32)
    actions = root["data"]["action"][:].astype(np.float32)
    episode_ends = root["meta"]["episode_ends"][:]
    return states, actions, episode_ends


def load_trajectories(path):
    # trajectories.npz written by benchmark.py, or the result folder that holds it
    if os.path.isdir(path):
        path = os.path.join(path, "trajectories.npz")
    data = np.load(path)
    return data["states"], data["actions"], data["episode_ends"]


def concat_episodes(*parts):
    # parts: (states, actions, episode_ends) tuples
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    states = np.concatenate([p[0] for p in parts])
    actions = np.concatenate([p[1] for p in parts])
    episode_ends = np.concatenate([p[2] + o for p, o in zip(parts, offsets)])
    return states, actions, episode_ends


def split_episodes(episode_ends, val_fraction=0.1, seed=0):
    # split by episode, neighbouring windows of an episode are almost identical
    n = len(episode_ends)
    n_val = max(1, round(n * val_fraction))
    perm = np.random.default_rng(seed).permutation(n)
    return sorted(perm[n_val:].tolist()), sorted(perm[:n_val].tolist())


def select_episodes(states, actions, episode_ends, episode_ids):
    starts = np.concatenate([[0], episode_ends[:-1]])
    keep = [np.arange(starts[e], episode_ends[e]) for e in episode_ids]
    lengths = [len(k) for k in keep]
    keep = np.concatenate(keep)
    return states[keep], actions[keep], np.cumsum(lengths)


def compute_stats(states6, actions):
    # cos and sin are already in [-1, 1]
    return {
        "pos": get_data_stats(states6[..., :4]),
        "action": get_data_stats(actions),
    }


def normalize_states(states6, stats):
    nstates = np.array(states6, dtype=np.float32)
    nstates[..., :4] = normalize_data(nstates[..., :4], stats["pos"])
    return nstates


def unnormalize_states(nstates6, stats):
    states = np.array(nstates6, dtype=np.float32)
    states[..., :4] = unnormalize_data(states[..., :4], stats["pos"])
    return states


class WorldModelDataset(torch.utils.data.Dataset):
    def __init__(self, states, actions, episode_ends, stats):
        self.nstates = normalize_states(state5_to_state6(states), stats)
        self.nactions = normalize_data(actions, stats["action"]).astype(np.float32)
        # no padding: repeated states would be fake dynamics
        indices = create_sample_indices(episode_ends, sequence_length=SEQ_LEN)
        self.indices = indices[:, :2]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start, end = self.indices[idx]
        states = self.nstates[start:end]
        actions = self.nactions[start:end]
        past = states[:N_PAST]                     # s0, s1
        acts = actions[N_PAST - 1:SEQ_LEN - 1]     # a1 .. a8
        target = states[N_PAST:]                   # s2 .. s9
        cond = np.concatenate([past.reshape(-1), acts.reshape(-1)])
        return {"cond": torch.from_numpy(cond), "target": torch.from_numpy(target)}


def make_datasets(path=None, val_fraction=0.1, seed=0, trajectories=()):
    # trajectories: rollouts of policies, added to the training set only,
    # so the validation episodes stay the same for every model
    # the statistics are computed on the training episodes only
    states, actions, episode_ends = load_demos(path or download_dataset())
    train_ids, val_ids = split_episodes(episode_ends, val_fraction, seed)
    train = select_episodes(states, actions, episode_ends, train_ids)
    val = select_episodes(states, actions, episode_ends, val_ids)
    if trajectories:
        train = concat_episodes(train, *[load_trajectories(p) for p in trajectories])
    stats = compute_stats(state5_to_state6(train[0]), train[1])
    return WorldModelDataset(*train, stats), WorldModelDataset(*val, stats), stats
