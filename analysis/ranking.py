"""Rank of the 28 policies in the simulator (left) and in each world model (right).

    python -m analysis.ranking
"""

import numpy as np

from analysis.common import VARIANTS, WORLD_MODELS, episode_scores, save, style


def ranks(x):  # 1 = best
    r = np.empty(len(x), int)
    r[np.argsort(-x)] = np.arange(1, len(x) + 1)
    return r


plt = style()
real = np.array([episode_scores(v).mean() for v in VARIANTS])
r_real = ranks(real)
n = len(VARIANTS)
cmap = plt.get_cmap("viridis")
fig, axes = plt.subplots(1, 4, figsize=(9.2, 3.4), sharey=True)
for ax, (wm, title) in zip(axes, WORLD_MODELS):
    r_im = ranks(np.array([episode_scores(v, wm).mean() for v in VARIANTS]))
    for k in np.argsort(-r_real):  # best policies drawn last, on top
        c = cmap(0.92 * (r_real[k] - 1) / (n - 1))
        ax.plot([0, 1], [r_real[k], r_im[k]], color=c, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([0, 1], [r_real[k], r_im[k]], color=c, s=30, edgecolor="white", lw=0.8, zorder=3)
    ax.set_title(title.replace(", ", "\n"), fontsize=16, color="#222", linespacing=1.3)
    ax.set_xlim(-0.15, 1.15)
    ax.set_xticks([0, 1], ["sim.", "WM"], color="#333")
    ax.tick_params(axis="x", length=0)
    for s in ["top", "right", "bottom", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, colors="#555")
axes[0].set_ylim(n + 0.8, 0.2)
axes[0].set_yticks([1, 10, 20, 28])
axes[0].set_ylabel("rank (1 = best)", color="#333")
fig.tight_layout(w_pad=0.6)
save(fig, "ranking")
