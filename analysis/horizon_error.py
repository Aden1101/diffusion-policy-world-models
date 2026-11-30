"""Error on the T position over the 8 predicted steps, on held-out demonstrations and on policy rollouts.

    python -m analysis.horizon_error            # plot from analysis/horizon_error.csv
    python -m analysis.horizon_error --compute  # recompute the csv (needs the checkpoints and trajectories.npz)

The rollouts are the 50-episode test runs of the policies (results/sim/*_50_300_100000), never used
for training. Each model predicts 8 steps from windows of 2 true states, taken every step on the
demonstrations and every 10 steps on the rollouts.
"""

import argparse
import csv
import glob

import numpy as np

from analysis.common import save, style

CSV = "analysis/horizon_error.csv"
SETS = [("demos", "held-out demonstrations"), ("rollouts", "policy rollouts")]
LINES = [  # key, label, color, style, marker
    ("still", "block stays still", "#999999", (0, (4, 3)), None),
    ("wm_mlp", "MLP, demos", "#eb6834", "-", "o"),
    ("wm_unet", "U-Net, demos", "#eb6834", (0, (5, 2)), "s"),
    ("wm_mlp_traj", "MLP, demos + rollouts", "#2a78d6", "-", "o"),
    ("wm_unet_traj", "U-Net, demos + rollouts", "#2a78d6", (0, (5, 2)), "s"),
]


def windows(states, actions, ends, stride):
    starts = np.concatenate([[0], ends[:-1]])
    past, acts, true = [], [], []
    for s, e in zip(starts, ends):
        for i in range(s, e - 10 + 1, stride):
            past.append(states[i:i + 2]); acts.append(actions[i + 1:i + 9]); true.append(states[i + 2:i + 10])
    return np.array(past), np.array(acts), np.array(true)


def compute():
    import torch
    from diffusion_policy.policy import get_device
    from world_model.dataset import download_dataset, load_demos, select_episodes, split_episodes
    from world_model.model import load_world_model, predict_states

    states, actions, ends = load_demos(download_dataset())
    _, val_ids = split_episodes(ends)
    sets = {"demos": windows(*select_episodes(states, actions, ends, val_ids), 1)}
    parts = []
    for f in sorted(glob.glob("results/sim/ddpm_seed0*_50_300_100000/trajectories.npz")) + \
             sorted(glob.glob("results/sim/fm_seed0*_50_300_100000/trajectories.npz")):
        z = np.load(f)
        parts.append(windows(z["states"], z["actions"], z["episode_ends"], 10))
    sets["rollouts"] = tuple(np.concatenate(x) for x in zip(*parts))

    device = get_device()
    rows = []
    for set_name, (past, acts, true) in sets.items():
        preds = {"still": np.repeat(past[:, 1:], 8, axis=1)}
        for wm_name, _, _, _, _ in LINES[1:]:
            wm = load_world_model(f"checkpoints/{wm_name}.ckpt", device)
            torch.manual_seed(0)
            preds[wm_name] = np.concatenate([predict_states(*wm, past[i:i + 1024], acts[i:i + 1024], 10)
                                             for i in range(0, len(past), 1024)])
        for name, pred in preds.items():
            err = np.linalg.norm(pred[..., 2:4] - true[..., 2:4], axis=-1).mean(0)
            rows.append([set_name, name] + [f"{e:.3f}" for e in err])
            print(set_name, name, " ".join(f"{e:5.2f}" for e in err))
    with open(CSV, "w", newline="") as f:
        csv.writer(f).writerows([["set", "model"] + [f"step{k}" for k in range(1, 9)]] + rows)


parser = argparse.ArgumentParser()
parser.add_argument("--compute", action="store_true")
if parser.parse_args().compute:
    compute()

with open(CSV) as f:
    err = {(r["set"], r["model"]): [float(r[f"step{k}"]) for k in range(1, 9)] for r in csv.DictReader(f)}

plt = style(**{"axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
steps = np.arange(1, 9)
for ax, (key, title) in zip(axes, SETS):
    for k, label, color, ls, marker in LINES:
        ax.plot(steps, err[(key, k)], color=color, ls=ls, lw=2, marker=marker, ms=5,
                markeredgecolor="white", markeredgewidth=1, label=label)
    ax.set_title(title, fontsize=17, color="#222")
    ax.set_xticks(steps)
    ax.set_xlabel("predicted step", color="#333")
    ax.grid(color="#eee", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 17.5)
axes[0].set_ylabel("error (px)", color="#333")
axes[0].set_yticks([0, 5, 10, 15])
handles, labels = axes[0].get_legend_handles_labels()
order = [0, 3, 1, 4, 2]  # legend filled by columns: demos models on the first row, + rollouts on the second
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=3,
           frameon=False, fontsize=14, columnspacing=1.4, handlelength=2.2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.19, 1, 1))
save(fig, "horizon_error")
