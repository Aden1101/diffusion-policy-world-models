"""How well each world model ranks the 28 policies, and the noise floor of the simulator.

    python -m analysis.ranking_metrics
"""

import numpy as np

from analysis.common import VARIANTS, WORLD_MODELS, episode_scores, pairs_in_order

real_episodes = np.array([episode_scores(v) for v in VARIANTS])  # (28 policies, 150 situations)
real = real_episodes.mean(1)

print(f"{'world model':26s} {'pairs in order':>15s} {'gap > 0.05':>11s} {'bias':>7s}")
for wm, name in WORLD_MODELS:
    imagined = np.array([episode_scores(v, wm).mean() for v in VARIANTS])
    print(f"{name:26s} {pairs_in_order(real, imagined):15.0%} "
          f"{pairs_in_order(real, imagined, 0.05):11.0%} {np.mean(imagined - real):+7.3f}")

# noise floor: the simulator compared with itself on two random halves of the 150 situations
rng = np.random.default_rng(0)
n = real_episodes.shape[1]
floor = []
for _ in range(1000):
    perm = rng.permutation(n)
    a, b = perm[: n // 2], perm[n // 2:]
    floor.append(pairs_in_order(real_episodes[:, a].mean(1), real_episodes[:, b].mean(1)))
lo, med, hi = np.percentile(floor, [5, 50, 95])
print(f"{'simulator, two halves':26s} {med:15.0%}   (5 to 95 %: {lo:.0%} to {hi:.0%})")
