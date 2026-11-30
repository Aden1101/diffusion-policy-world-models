"""The same episode in the simulator and in three world models, as a GIF (assets/traversal.gif).

    python -m analysis.traversal_gif [--seed 100004]

The DDPM policy (100 steps) plays from the same initial state everywhere. A red frame marks the
steps where the agent is inside the T, which the simulator never allows.
"""

import argparse

import numpy as np
import pymunk
import shapely.geometry as sg
import torch
from PIL import Image, ImageDraw, ImageFont

import diffusion_policy.pusht_env as pusht_env
from diffusion_policy.policy import get_device
from diffusion_policy.pusht_env import PushTEnv, pymunk_to_shapely
from imagine import Renderer, imagine_steps, make_policy, rollout_real
from world_model.model import load_world_model

WORLD_MODELS = [("wm_mlp", "MLP, demos"), ("wm_unet", "U-Net, demos"), ("wm_mlp_traj", "MLP, demos + rollouts")]

# draw shapes only, without the contact points
_init = pusht_env.DrawOptions.__init__
def _no_contacts(self, *a, **k):
    _init(self, *a, **k)
    self.flags = pymunk.SpaceDebugDrawOptions.DRAW_SHAPES | pymunk.SpaceDebugDrawOptions.DRAW_CONSTRAINTS
pusht_env.DrawOptions.__init__ = _no_contacts

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=100004, help="between 100000 and 100019")
parser.add_argument("--max-steps", type=int, default=300)
args = parser.parse_args()

device = get_device()
policy = make_policy("checkpoints/ddpm_seed0.ckpt", "DDPM", 100, device)
R = Renderer(384)


def inside_t(state):
    R.set_state(state)
    block = pymunk_to_shapely(R.env.block, R.env.block.shapes).buffer(0)
    return block.contains(sg.Point(*state[:2]))


def imagined_episode(wm_name):
    # the first 20 test situations are imagined together, as for the README figure,
    # so that the policy draws the same noise
    seeds = list(range(100000, 100020))
    torch.manual_seed(0)
    wm = load_world_model(f"checkpoints/{wm_name}.ckpt", device)
    states = []
    for seed in seeds:
        env = PushTEnv()
        env.seed(seed)
        obs, _ = env.reset()
        states.append([obs])
    for _ in range(args.max_steps // 8):
        past = np.stack([np.stack(s[-2:]) if len(s) > 1 else np.stack([s[0], s[0]]) for s in states])
        imagined = imagine_steps(wm, past, policy(past), 8, 10)
        for i in range(len(seeds)):
            states[i].extend(imagined[i])
    return np.array(states[seeds.index(args.seed)])


torch.manual_seed(0)
episodes = [("Simulator", np.array(rollout_real(policy, args.seed, 8, args.max_steps)))]
episodes += [(name, imagined_episode(wm)) for wm, name in WORLD_MODELS]

font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)


def panel(state, t, title, best, inside):
    img = R.frames([state], "")[0][44:]
    head = Image.new("RGB", (img.shape[1], 52), "white")
    draw = ImageDraw.Draw(head)
    draw.text((8, 5), title, font=font, fill=(20, 20, 20))
    draw.text((8, 29), f"step {t}   max coverage {best:.2f}", font=small, fill=(90, 90, 90))
    if inside:
        draw.text((img.shape[1] - 150, 29), "agent inside the T", font=small, fill=(200, 30, 30))
        img = img.copy()
        img[:5] = img[-5:] = img[:, :5] = img[:, -5:] = (220, 40, 40)
    return np.concatenate([np.array(head), img])


T = max(len(states) for _, states in episodes)
best, frozen = [0.0] * len(episodes), [None] * len(episodes)
frames = []
for t in range(T):
    row = []
    for k, (name, states) in enumerate(episodes):
        tt = min(t, len(states) - 1) if frozen[k] is None else frozen[k]
        best[k] = max(best[k], R.coverage(states[tt]))
        if frozen[k] is None and best[k] > 0.95:  # stop after success, like the simulator
            frozen[k] = tt
        inside = k > 0 and inside_t(states[tt])
        p = panel(states[tt], tt, name, best[k], inside)
        row += [p, np.full((p.shape[0], 6, 3), 255, np.uint8)]
    frames.append(np.concatenate(row[:-1], axis=1))

# every other frame, 60 % size, 64 colours: about 1 MB
images = [Image.fromarray(f).resize((f.shape[1] * 6 // 10, f.shape[0] * 6 // 10), Image.LANCZOS)
          .quantize(colors=64, method=Image.MEDIANCUT) for f in frames[::2]]
images[0].save("assets/traversal.gif", save_all=True, append_images=images[1:], duration=150, loop=0, optimize=True)
print(f"wrote assets/traversal.gif, {len(images)} frames, final max coverage {[round(b, 2) for b in best]}")
