"""Redraw the poster figure of multimodality.py from a saved samples.npz.

    python -m analysis.plot_multimodality_poster results/multimodality/flipped_stem
    python -m analysis.plot_multimodality_poster results/multimodality/flipped_stem --samplers DDPM-100 FM-10

Writes poster_closed_loop.png and .pdf next to samples.npz, without running any policy.
"""

import argparse
import os

from multimodality import POSTER_SAMPLERS, load_results, plot_poster

p = argparse.ArgumentParser()
p.add_argument("scene_dir")
p.add_argument("--samplers", nargs="+", default=list(POSTER_SAMPLERS))
p.add_argument("--panel-in", type=float, default=2.5, help="panel size in inches")
p.add_argument("--title-pt", type=float, default=18)
p.add_argument("--label-pt", type=float, default=14)
args = p.parse_args()

state, results = load_results(os.path.join(args.scene_dir, "samples.npz"))
for name, res in results.items():
    s = res["closed"]
    print(f"{name}: left {s['left']:.0%}  right {s['right']:.0%}  centre {s['center']:.0%}")
plot_poster(state, results, "closed", os.path.join(args.scene_dir, "poster_closed_loop"),
            names=args.samplers, panel_in=args.panel_in, title_pt=args.title_pt, label_pt=args.label_pt)
