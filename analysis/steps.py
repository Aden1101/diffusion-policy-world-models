"""Score against the number of sampling steps, on the 150 test situations (bands: one standard error).

    python -m analysis.steps
"""

import numpy as np

from analysis.common import episode_scores, save, style

K = np.array([1, 2, 5, 10, 20])
LINES = [("DDIM", "ddpm_seed0", "DDIM", "#2a78d6"),
         ("flow matching", "fm_seed0", "FM", "#eb6834")]

plt = style(**{"axes.edgecolor": "#999"})
fig, ax = plt.subplots(figsize=(9.2, 3.6))

ref = episode_scores(("ddpm_seed0", "DDPM", 100, 8)).mean()
ax.axhline(ref, color="#888", lw=1.4, ls=(0, (5, 4)), zorder=1)
ax.text(K[0], ref + 0.11, "DDPM, 100 steps", color="#666", fontsize=14, va="center", ha="left")

for label, ckpt, sampler, color in LINES:
    s = [episode_scores((ckpt, sampler, k, 8)) for k in K]
    m = np.array([x.mean() for x in s])
    se = np.array([x.std() / np.sqrt(len(x)) for x in s])
    ax.fill_between(K, m - se, m + se, color=color, alpha=0.15, lw=0, zorder=2)
    ax.plot(K, m, color=color, lw=2.6, marker="o", ms=7, zorder=3)
    ax.text(K[-1] * 1.1, m[-1] + (0.04 if label == "flow matching" else -0.05), label,
            color=color, fontsize=16, va="center", ha="left")
    ax.annotate(f"{m[0]:.2f}", (K[0], m[0]), xytext=(0, -20) if m[0] > 0.5 else (10, 0),
                textcoords="offset points", color=color, fontsize=15, va="center",
                ha="center" if m[0] > 0.5 else "left")

ax.set_xscale("log")
ax.set_xticks(K, [str(k) for k in K])
ax.minorticks_off()
ax.set_xlim(0.85, 20 * 1.05)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("number of sampling steps", color="#333")
ax.set_ylabel("score", color="#333")
ax.grid(axis="y", color="#eee", lw=1)
ax.set_axisbelow(True)
fig.tight_layout()
save(fig, "steps")
