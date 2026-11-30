"""Shared by the analysis scripts: the 28 policy variants, their scores, the figure style.

Run the scripts from the repository root as modules, e.g. python -m analysis.ranking
"""

import csv
import glob
import os

import numpy as np

# checkpoint, sampler, sampling steps, action horizon
VARIANTS = [
    ("ddpm_seed0", "DDPM", 100, 8),
    ("ddpm_seed0", "DDPM", 10, 8),
    ("ddpm_seed0", "DDIM", 1, 8),
    ("ddpm_seed0", "DDIM", 2, 8),
    ("ddpm_seed0", "DDIM", 5, 8),
    ("ddpm_seed0", "DDIM", 10, 8),
    ("ddpm_seed0", "DDIM", 20, 8),
    ("ddpm_seed0", "DDPM", 100, 1),
    ("ddpm_seed0", "DDPM", 100, 2),
    ("ddpm_seed0", "DDPM", 100, 4),
    ("ddpm_seed0", "DDPM", 100, 15),
    ("ddpm_seed0_ep0010", "DDPM", 100, 8),
    ("ddpm_seed0_ep0020", "DDPM", 100, 8),
    ("ddpm_seed0_ep0050", "DDPM", 100, 8),
    ("ddpm_seed0_ep0100", "DDPM", 100, 8),
    ("ddpm_seed0_ep0200", "DDPM", 100, 8),
    ("ddpm_seed0_ep0050", "DDIM", 10, 8),
    ("ddpm_seed0", "DDIM", 5, 1),
    ("ddpm_seed0_ep0100", "DDIM", 2, 8),
    ("ddpm_seed0", "DDIM", 10, 15),
    ("fm_seed0", "FM", 1, 8),
    ("fm_seed0", "FM", 2, 8),
    ("fm_seed0", "FM", 5, 8),
    ("fm_seed0", "FM", 10, 8),
    ("fm_seed0", "FM", 20, 8),
    ("fm_seed0_ep0010", "FM", 10, 8),
    ("fm_seed0_ep0050", "FM", 10, 8),
    ("fm_seed0", "FM", 10, 2),
]

# the 150 test situations: 50 episodes from seed 100000, then 100 from seed 100050
RUNS = ["50_300_100000", "100_300_100050"]

WORLD_MODELS = [
    ("wm_mlp", "MLP, demos"),
    ("wm_unet", "U-Net, demos"),
    ("wm_mlp_traj", "MLP, demos + rollouts"),
    ("wm_unet_traj", "U-Net, demos + rollouts"),
]


def episode_scores(variant, wm=None, column="score"):
    """Per-episode values over the 150 test situations, in the simulator (wm=None) or in a world model."""
    ckpt, sampler, steps, horizon = variant
    out = []
    for run in RUNS:
        tail = f"state_{sampler}_{steps}_{horizon}_{run}"
        path = f"results/sim/{ckpt}_{tail}" if wm is None else f"results/imagined/{ckpt}_{wm}_{tail}"
        with open(os.path.join(path, "metrics.csv")) as f:
            out += [float(row[column]) for row in csv.DictReader(f)]
    return np.array(out)


def pairs_in_order(x, y, min_gap=0.0):
    """Fraction of policy pairs ordered the same way by x and y, among pairs whose x differ by more than min_gap."""
    i, j = np.triu_indices(len(x), 1)
    keep = np.abs(x[i] - x[j]) > min_gap
    return np.mean(np.sign(x[i] - x[j])[keep] == np.sign(y[i] - y[j])[keep])


def style(**rc):
    """Same font as the poster (TeX Gyre Pagella from TeX Live), light axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    for f in glob.glob(os.path.expanduser("~/texlive/*/texmf-dist/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf")):
        fm.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "TeX Gyre Pagella", "mathtext.fontset": "custom", "font.size": 17,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999", "xtick.color": "#444", "ytick.color": "#444", **rc})
    return plt


def save(fig, name):
    """PNG in assets/ for the README, and PDF in docs/poster/ when that folder exists."""
    fig.savefig(f"assets/{name}.png", dpi=160, bbox_inches="tight")
    if os.path.isdir("docs/poster"):
        fig.savefig(f"docs/poster/{name}.pdf", bbox_inches="tight")
    print(f"wrote assets/{name}.png")
