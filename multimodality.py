"""Multimodality of the action distribution: DDPM, DDIM and flow matching.

Push-T has states where two behaviours are equally good, for instance going
around the T by the left or by the right. A policy that represents the action
distribution well should produce both, in similar proportions, and commit to
one of them during an episode. A policy that averages the modes goes straight
into the block; a policy that has collapsed always picks the same side.

The test uses mirror-symmetric scenes. The goal is the T at (256, 256) with
angle pi/4, whose axis of symmetry is the anti-diagonal x + y = 512, which is
also an axis of symmetry of the square arena. A scene puts the block and the
agent on that axis, with the block either on the goal angle or upside down, so
the whole scene is symmetric and left and right are equally good by symmetry.
The signed distance to the axis then tells which side a trajectory takes.

Two measurements per sampler:

open loop    N action sequences sampled from the same observation. Each one is
             classified by its largest lateral deviation: left, right, or
             centre when it stays within --center-px of the axis.
closed loop  M episodes played from the same scene with different noise. The
             side of an episode is the side of its widest excursion from the
             axis, i.e. the side the agent goes around the T; a switch is a crossing from one side to the
             other after that, within the first --commit-steps steps (later the agent
             crosses the axis anyway while turning the T).

Outputs in <output-dir>/<scene>/: summary.csv, samples.npz, open_loop.png,
closed_loop.png, and poster_open_loop / poster_closed_loop (.png, .pdf), one
row of panels cropped on the scene, sized for the poster.

Example:
    python multimodality.py --ddpm-ckpt pusht_state.ckpt --fm-ckpt fm_seed0.ckpt \\
        --samplers DDPM:100 DDIM:10 DDIM:1 FM:10 FM:1
"""

import argparse
import collections
import csv
import os

import gdown
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from tqdm.auto import tqdm

from diffusion_policy.dataset import (
    ACTION_DIM,
    OBS_HORIZON,
    PRED_HORIZON,
    download_dataset,
    load_stats,
    normalize_data,
    unnormalize_data,
)
from diffusion_policy.flow_matching import euler_sample
from diffusion_policy.policy import build_nets, get_device, load_weights, obs_cond
from diffusion_policy.pusht_env import PushTEnv

PRETRAINED_STATE = ("pusht_state_100ep.ckpt", "1mHDr_DEZSdiGo9yecL50BBQYzR8Fjhl_&confirm=t")

# axis of symmetry of the goal and of the arena: through CENTER, along AXIS
CENTER = np.array([256.0, 256.0])
AXIS = np.array([-1.0, 1.0]) / np.sqrt(2)    # local +y of the goal T (towards the stem)
NORMAL = np.array([1.0, 1.0]) / np.sqrt(2)   # lateral direction, positive = "right"
GOAL_ANGLE = np.pi / 4


def on_axis(u):
    """Point at signed distance u from the centre along the axis."""
    return CENTER + u * AXIS


def scene_state(block_u, flipped, agent_u):
    """State (agent x, y, block x, y, angle) with everything on the axis."""
    angle = GOAL_ANGLE + (np.pi if flipped else 0.0)
    return np.array([*on_axis(agent_u), *on_axis(block_u), angle % (2 * np.pi)])


# block at the goal position but upside down; the agent must go around it
# to rotate it, by either side. In the flipped T, the bar spans u in [-30, 0]
# and the stem u in [-120, -30].
SCENES = {
    "flipped_stem": scene_state(0, True, -170),   # agent past the tip of the stem
    "flipped_bar": scene_state(0, True, 70),      # agent facing the flat side of the bar
    "shifted": scene_state(-90, False, -200),     # right angle, too far: one straight push
}


def lateral(points):
    """Signed distance to the axis, in pixels, for points (..., 2)."""
    return (np.asarray(points) - CENTER) @ NORMAL


class Sampler:
    def __init__(self, kind, steps, nets, stats, device):
        self.kind, self.steps = kind, steps
        self.nets, self.stats, self.device = nets, stats, device
        if kind in ("DDPM", "DDIM"):
            cls = DDPMScheduler if kind == "DDPM" else DDIMScheduler
            self.scheduler = cls(
                num_train_timesteps=100,
                beta_schedule="squaredcos_cap_v2",
                clip_sample=True,
                prediction_type="epsilon",
            )
            self.scheduler.set_timesteps(steps)

    @property
    def name(self):
        return f"{self.kind}-{self.steps}"

    @torch.no_grad()
    def __call__(self, obs_seqs):
        """obs_seqs: (B, obs_horizon, 5) states. Returns (B, pred_horizon, 2) actions in pixels."""
        nobs = normalize_data(np.asarray(obs_seqs), stats=self.stats["obs"])
        nobs = torch.from_numpy(nobs).to(self.device, dtype=torch.float32)
        cond = obs_cond(self.nets, "state", {"obs": nobs})
        shape = (nobs.shape[0], PRED_HORIZON, ACTION_DIM)
        net = self.nets["noise_pred_net"]
        if self.kind == "FM":
            x = euler_sample(net, cond, shape, self.steps, self.device)
        else:
            x = torch.randn(shape, device=self.device)
            for k in self.scheduler.timesteps:
                eps = net(sample=x, timestep=k, global_cond=cond)
                x = self.scheduler.step(model_output=eps, timestep=k, sample=x).prev_sample
        return unnormalize_data(x.cpu().numpy(), stats=self.stats["action"])


def classify(lat, center_px):
    """-1 left, 0 centre, +1 right, from the largest lateral deviation."""
    i = np.argmax(np.abs(lat))
    return 0 if abs(lat[i]) < center_px else int(np.sign(lat[i]))


def first_side_and_switches(lat, center_px):
    side, switches = 0, 0
    for v in lat:
        s = 0 if abs(v) < center_px else int(np.sign(v))
        if s == 0:
            continue
        if side == 0:
            side = s
        elif s != side:
            switches += 1
            side = s
    first = next((int(np.sign(v)) for v in lat if abs(v) >= center_px), 0)
    return first, switches


def mode_stats(sides):
    sides = np.asarray(sides)
    n = len(sides)
    left, right, center = (sides == -1).sum(), (sides == 1).sum(), (sides == 0).sum()
    lr = max(left, right)
    return {
        "left": left / n,
        "right": right / n,
        "center": center / n,
        # 1 = both sides equally often, 0 = always the same side
        "balance": (min(left, right) / lr) if lr else 0.0,
    }


def closed_loop(sampler, state, episodes, max_steps, action_horizon):
    envs, deques = [], []
    for _ in range(episodes):
        env = PushTEnv()
        env.reset_to_state = state
        obs, _ = env.reset()
        envs.append(env)
        deques.append(collections.deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON))
    agent = [[d[-1][:2]] for d in deques]
    rewards = [[0.0] for _ in envs]
    done = [False] * episodes
    steps = [0] * episodes
    start = OBS_HORIZON - 1
    with tqdm(total=max_steps, desc=f"{sampler.name} closed loop", leave=False) as pbar:
        while not all(done):
            active = [i for i in range(episodes) if not done[i]]
            actions = sampler(np.stack([np.stack(deques[i]) for i in active]))
            for j, i in enumerate(active):
                for a in actions[j, start:start + action_horizon]:
                    obs, r, success, _, _ = envs[i].step(a)
                    deques[i].append(obs)
                    agent[i].append(obs[:2])
                    rewards[i].append(r)
                    steps[i] += 1
                    if success or steps[i] >= max_steps:
                        done[i] = True
                        break
            pbar.update(min(action_horizon, pbar.total - pbar.n))
    return [np.array(a) for a in agent], [max(r) for r in rewards], steps


def plot(scene, state, results, key, out, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = PushTEnv(render_size=512, render_action=False)
    env.reset_to_state = state
    env.reset()
    background = env.render(mode="rgb_array")
    colors = {-1: "tab:blue", 0: "tab:gray", 1: "tab:red"}

    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.4), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.3]})
    for col, (name, res) in enumerate(results.items()):
        ax = axes[0, col]
        ax.imshow(background, extent=(0, 512, 512, 0))
        for path, side in zip(res[key + "_paths"], res[key + "_sides"]):
            ax.plot(path[:, 0], path[:, 1], color=colors[side], alpha=0.35, lw=1)
        ends = np.array([CENTER - 300 * AXIS, CENTER + 300 * AXIS])
        ax.plot(ends[:, 0], ends[:, 1], "k--", lw=0.6)
        ax.set_xlim(0, 512)
        ax.set_ylim(512, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        s = res[key]
        ax.set_title(f"{name}\nL {s['left']:.0%}  R {s['right']:.0%}  C {s['center']:.0%}", fontsize=9)

        ax = axes[1, col]
        dev = res[key + "_dev"]
        lim = max(1.0, np.abs(dev).max())
        ax.hist(dev, bins=np.linspace(-lim, lim, 31), color="0.4")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("signed max deviation (px)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{scene}: {title}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


POSTER_LABELS = {"DDPM": "DDPM", "DDIM": "DDIM", "FM": "FM"}
POSTER_SAMPLERS = ("DDPM-100", "DDIM-10", "FM-10", "FM-1")


def plot_poster(state, results, key, out, half=200, names=POSTER_SAMPLERS, panel_in=2.5,
                title_pt=18, label_pt=14):
    """One row of square panels centred on the goal, sized for the poster.

    At the poster's column width (about 26 cm, i.e. 4 panels of 2.5 in), the
    fonts print at their nominal size. FM stands for flow matching.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"]})
    env = PushTEnv(render_size=512, render_action=False)
    env.reset_to_state = state
    env.reset()
    background = env.render(mode="rgb_array")
    colors = {-1: "#2b4c9b", 0: "#8a8a8a", 1: "#d9381e"}
    cx, cy = CENTER  # the closed-loop paths loop around the goal

    names = [n for n in names if n in results] or list(results)
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(panel_in * n, panel_in + 0.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        res = results[name]
        kind, steps = name.split("-")
        ax.imshow(background, extent=(0, 512, 512, 0))
        for path, side in zip(res[key + "_paths"], res[key + "_sides"]):
            ax.plot(path[:, 0], path[:, 1], color=colors[side], alpha=0.25, lw=1.0)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy + half, cy - half)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("0.7")
        unit = "step" if steps == "1" else "steps"
        ax.set_title(f"{POSTER_LABELS[kind]}, {steps} {unit}", fontsize=title_pt, pad=4)
        s = res[key]
        ax.text(0.5, 0.03, f"left {s['left']:.0%} · right {s['right']:.0%}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=label_pt,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    fig.tight_layout(pad=0.2, w_pad=0.5)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def load_results(path, center_px=15.0):
    """Closed-loop results of one scene, rebuilt from its samples.npz."""
    d = np.load(path)
    names = [k[: -len("_closed_scores")] for k in d.files if k.endswith("_closed_scores")]
    results = {}
    for name in names:
        agent = [d[f"{name}_closed_agent_{i}"] for i in range(len(d[f"{name}_closed_scores"]))]
        sides = [classify(lateral(a), center_px) for a in agent]
        results[name] = {"closed_paths": agent, "closed_sides": sides, "closed": mode_stats(sides)}
    return d["state"], results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ddpm-ckpt", default=None, help="DDPM checkpoint for DDPM and DDIM (default: authors' state checkpoint)")
    p.add_argument("--fm-ckpt", default=None, help="checkpoint trained with train.py --method fm")
    p.add_argument("--samplers", nargs="+", default=["DDPM:100", "DDIM:10", "DDIM:1", "FM:10", "FM:1"],
                   help="KIND:STEPS with KIND in DDPM, DDIM, FM")
    p.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    p.add_argument("--num-samples", type=int, default=256, help="open-loop samples per sampler")
    p.add_argument("--num-episodes", type=int, default=50, help="closed-loop episodes per sampler, 0 to skip")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--action-horizon", type=int, default=8)
    p.add_argument("--center-px", type=float, default=15.0, help="half-width of the central band (agent radius)")
    p.add_argument("--commit-steps", type=int, default=48,
                   help="steps at the start of an episode where side switches are counted; later the agent "
                        "has to cross the axis anyway to turn the T")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="results/multimodality")
    args = p.parse_args()

    device = get_device()
    stats = load_stats(download_dataset())

    ddpm_ckpt = args.ddpm_ckpt
    if ddpm_ckpt is None and any(s.split(":")[0] != "FM" for s in args.samplers):
        ddpm_ckpt, gid = PRETRAINED_STATE
        if not os.path.isfile(ddpm_ckpt):
            gdown.download(id=gid, output=ddpm_ckpt, quiet=False)
    nets_cache = {}

    def nets_for(path):
        if path not in nets_cache:
            nets = build_nets("state").to(device)
            load_weights(nets, path, device)
            nets_cache[path] = nets.eval()
        return nets_cache[path]

    samplers = []
    for spec in args.samplers:
        kind, steps = spec.split(":")
        if kind not in ("DDPM", "DDIM", "FM"):
            p.error(f"unknown sampler {kind}")
        ckpt = args.fm_ckpt if kind == "FM" else ddpm_ckpt
        if ckpt is None:
            p.error("FM samplers need --fm-ckpt")
        samplers.append(Sampler(kind, int(steps), nets_for(ckpt), stats, device))

    start = OBS_HORIZON - 1
    for scene in args.scenes:
        state = SCENES[scene]
        out_dir = os.path.join(args.output_dir, scene)
        os.makedirs(out_dir, exist_ok=True)
        obs = np.stack([state] * OBS_HORIZON)
        rows, results, arrays = [], {}, {}
        for sampler in samplers:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            res = {}

            # open loop: the executed part of the predicted sequence, from the agent
            acts = sampler(np.repeat(obs[None], args.num_samples, axis=0))
            paths = np.concatenate([np.repeat(state[None, :2], len(acts), 0)[:, None], acts[:, start:]], axis=1)
            lat = lateral(paths)
            res["open_paths"] = paths
            res["open_sides"] = [classify(l, args.center_px) for l in lat]
            res["open_dev"] = np.array([l[np.argmax(np.abs(l))] for l in lat])
            res["open"] = mode_stats(res["open_sides"])
            flat = acts[:, start:].reshape(len(acts), -1)
            sub = flat[: min(len(flat), 256)]
            d = np.sqrt(((sub[:, None] - sub[None]) ** 2).sum(-1) / PRED_HORIZON)
            diversity = d[np.triu_indices(len(sub), 1)].mean()
            arrays[f"{sampler.name}_open_actions"] = acts

            row = {"scene": scene, "sampler": sampler.kind, "steps": sampler.steps,
                   **{f"open_{k}": round(float(v), 3) for k, v in res["open"].items()},
                   "open_diversity_px": round(float(diversity), 1)}

            if args.num_episodes > 0:
                agent, scores, lengths = closed_loop(sampler, state, args.num_episodes,
                                                     args.max_steps, args.action_horizon)
                firsts, switches = zip(*(first_side_and_switches(lateral(a)[: args.commit_steps], args.center_px) for a in agent))
                res["closed_paths"] = agent
                # side of the widest excursion: the side the agent goes around the T
                sides = [classify(lateral(a), args.center_px) for a in agent]
                res["closed_sides"] = sides
                res["closed_dev"] = np.array([lateral(a)[np.argmax(np.abs(lateral(a)))] for a in agent])
                res["closed"] = mode_stats(sides)
                row.update({f"closed_{k}": round(float(v), 3) for k, v in res["closed"].items()})
                row.update({
                    "closed_switch_rate": round(float(np.mean(np.array(switches) > 0)), 3),
                    "closed_score": round(float(np.mean(scores)), 3),
                    "closed_success": round(float(np.mean(np.array(scores) >= 1.0)), 3),
                })
                for i, a in enumerate(agent):
                    arrays[f"{sampler.name}_closed_agent_{i}"] = a
                arrays[f"{sampler.name}_closed_scores"] = np.array(scores)
            rows.append(row)
            results[sampler.name] = res
            print(row)

        with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(os.path.join(out_dir, "samples.npz"), state=state, **arrays)
        plot(scene, state, results, "open", os.path.join(out_dir, "open_loop.png"),
             f"{args.num_samples} sampled action sequences from the same observation")
        plot_poster(state, results, "open", os.path.join(out_dir, "poster_open_loop"))
        if args.num_episodes > 0:
            plot_poster(state, results, "closed", os.path.join(out_dir, "poster_closed_loop"))
            plot(scene, state, results, "closed", os.path.join(out_dir, "closed_loop.png"),
                 f"agent path in {args.num_episodes} episodes from the same state")


if __name__ == "__main__":
    main()
