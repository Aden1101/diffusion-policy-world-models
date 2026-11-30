import argparse
import collections
import csv
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from tqdm.auto import tqdm

from diffusion_policy.flow_matching import euler_sample
from diffusion_policy.dataset import (
    ACTION_DIM,
    OBS_HORIZON,
    PRED_HORIZON,
    download_dataset,
    load_stats,
    normalize_data,
    unnormalize_data,
)
from diffusion_policy.policy import build_nets, get_device, load_weights, obs_cond
from diffusion_policy.pusht_env import PushTEnv, pymunk_to_shapely
from world_model.model import load_world_model, predict_states
from world_model.dataset import N_FUTURE

SUCCESS_COVERAGE = 0.95


class Renderer:
    # a simulator only used to draw a state and compute its coverage, without physics
    def __init__(self, size=256):
        self.size = size
        self.env = PushTEnv(render_size=size, render_action=False)
        self.env.reset()

    def set_state(self, state):
        env = self.env
        env.agent.position = state[:2].tolist()
        env.block.angle = float(state[4])
        env.block.position = state[2:4].tolist()
        env.space.reindex_shapes_for_body(env.agent)
        env.space.reindex_shapes_for_body(env.block)

    def coverage(self, state):
        # same computation as the reward of the simulator
        self.set_state(state)
        env = self.env
        goal = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
        block = pymunk_to_shapely(env.block, env.block.shapes)
        return goal.intersection(block).area / goal.area

    def frames(self, states, title):
        frames, best = [], 0.0
        for t, state in enumerate(states):
            self.set_state(state)
            img = self.env.render(mode="rgb_array")
            cover = self.coverage(state)
            best = max(best, cover)
            header = np.full((44, img.shape[1], 3), 255, dtype=np.uint8)
            cv2.putText(header, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(header, f"step {t}  coverage {cover:.2f}  max {best:.2f}", (6, 37),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)
            frames.append(np.concatenate([header, img]))
        return frames


def make_policy(ckpt, sampler, num_inference_steps, device):
    nets = build_nets("state").to(device)
    load_weights(nets, ckpt, device)
    nets.eval()
    stats = load_stats(download_dataset())
    if sampler != "FM":
        scheduler_cls = DDPMScheduler if sampler == "DDPM" else DDIMScheduler
        scheduler = scheduler_cls(
            num_train_timesteps=100,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        scheduler.set_timesteps(num_inference_steps)

    @torch.no_grad()
    def predict_actions(obs):
        # obs (B,2,5) in env units -> the actions from the current step on (B,15,2)
        obs = np.array(obs, dtype=np.float32)
        obs[..., 4] %= 2 * np.pi  # the policy was trained with angles in [0, 2pi)
        nobs = torch.from_numpy(normalize_data(obs, stats["obs"])).to(device)
        cond = obs_cond(nets, "state", {"obs": nobs})
        shape = (len(obs), PRED_HORIZON, ACTION_DIM)
        if sampler == "FM":
            # flow-matching checkpoint: Euler steps on the learned velocity
            naction = euler_sample(nets["noise_pred_net"], cond, shape, num_inference_steps, device)
        else:
            naction = torch.randn(shape, device=device)
            for k in scheduler.timesteps:
                noise_pred = nets["noise_pred_net"](naction, k, global_cond=cond)
                naction = scheduler.step(noise_pred, k, naction).prev_sample
        action = unnormalize_data(naction.cpu().numpy(), stats["action"])
        return action[:, OBS_HORIZON - 1:]

    return predict_actions


def imagine_steps(wm, past, plan, n_steps, wm_steps):
    # past (B,2,5), plan (B,>=n_steps,2) -> the next n_steps imagined states (B,n_steps,5)
    # the world model takes 8 actions at a time; a shorter chunk repeats its last action
    states = []
    for i in range(0, n_steps, N_FUTURE):
        chunk = plan[:, i:i + N_FUTURE]
        if chunk.shape[1] < N_FUTURE:
            pad = np.repeat(chunk[:, -1:], N_FUTURE - chunk.shape[1], axis=1)
            chunk = np.concatenate([chunk, pad], axis=1)
        next_states = predict_states(*wm, past, chunk, wm_steps)
        next_states = next_states[:, :min(N_FUTURE, n_steps - i)]
        states.append(next_states)
        past = np.concatenate([past, next_states], axis=1)[:, -OBS_HORIZON:]
    return np.concatenate(states, axis=1)


def rollout_real(policy, seed, action_horizon, max_steps):
    env = PushTEnv()
    env.seed(seed)
    obs, _ = env.reset()
    obs_deque = collections.deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON)
    states, step_idx, done = [obs], 0, False
    while not (done or step_idx > max_steps):
        for action in policy(np.stack(obs_deque)[None])[0, :action_horizon]:
            obs, _, done, _, _ = env.step(action)
            obs_deque.append(obs)
            states.append(obs)
            step_idx += 1
            if done or step_idx > max_steps:
                break
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="pusht_state_100ep.ckpt")
    parser.add_argument("--wm-ckpt", default="checkpoints/wm_mlp.ckpt")
    # FM needs a checkpoint trained with train.py --method fm
    parser.add_argument("--sampler", choices=["DDPM", "DDIM", "FM"], default="DDPM")
    parser.add_argument("--num-inference-steps", type=int, default=100)
    # denoising steps of the world model, only used by the U-Net
    parser.add_argument("--wm-inference-steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--output-dir", default="results/imagined")
    # put the same episode played in the real simulator next to the imagined one
    parser.add_argument("--compare-real", action="store_true")
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")
    torch.manual_seed(args.start_seed)
    np.random.seed(args.start_seed)

    ckpt_name = os.path.splitext(os.path.basename(args.ckpt))[0]
    wm_name = os.path.splitext(os.path.basename(args.wm_ckpt))[0]
    name = f"{ckpt_name}_{wm_name}_state_{args.sampler}_{args.num_inference_steps}_{args.action_horizon}_{args.num_episodes}_{args.max_steps}_{args.start_seed}"
    output_path = os.path.join(args.output_dir, name)
    os.makedirs(output_path, exist_ok=True)

    policy = make_policy(args.ckpt, args.sampler, args.num_inference_steps, device)
    wm = load_world_model(args.wm_ckpt, device)
    renderer = Renderer()

    # same initial states as the real evaluation
    n = args.num_episodes
    seeds = [args.start_seed + episode for episode in range(n)]
    states = []
    for seed in seeds:
        env = PushTEnv()
        env.seed(seed)
        obs, _ = env.reset()
        states.append([obs])
    rewards = [[] for _ in range(n)]
    done = [False] * n
    success = [False] * n
    step_idx = [0] * n

    with tqdm(total=args.max_steps, desc="Imagine") as pbar:
        while not all(done[i] or success[i] for i in range(n)):
            active = [i for i in range(n) if not (done[i] or success[i])]
            past = np.stack([np.stack(([states[i][0]] + states[i])[-OBS_HORIZON:]) for i in active])
            plan = policy(past)
            imagined = imagine_steps(wm, past, plan, args.action_horizon, args.wm_inference_steps)

            for j, i in enumerate(active):
                for state in imagined[j]:
                    cover = renderer.coverage(state)
                    states[i].append(state)
                    rewards[i].append(np.clip(cover / SUCCESS_COVERAGE, 0, 1))
                    success[i] = cover > SUCCESS_COVERAGE
                    step_idx[i] += 1
                    if step_idx[i] > args.max_steps:
                        done[i] = True
                    if done[i] or success[i]:
                        break

            pbar.update(min(args.action_horizon, pbar.total - pbar.n))
            pbar.set_postfix(active=len(active))

    # video of the last episode
    video = renderer.frames(states[-1], "world model")
    if args.compare_real:
        real = rollout_real(policy, seeds[-1], args.action_horizon, args.max_steps)
        real = renderer.frames(real, "simulator")
        separator = np.full((video[0].shape[0], 4, 3), 200, dtype=np.uint8)
        video = [
            np.concatenate([real[min(t, len(real) - 1)], separator, video[min(t, len(video) - 1)]], axis=1)
            for t in range(max(len(real), len(video)))
        ]
    imageio.mimsave(os.path.join(output_path, "video.mp4"), video, fps=10)

    metrics = []
    for i, seed in enumerate(seeds):
        print(f"seed {seed} score: {max(rewards[i])}")
        metrics.append({"seed": seed, "success": success[i], "episode_length": step_idx[i], "score": max(rewards[i]), "action_horizon": args.action_horizon, "num_inference_steps": args.num_inference_steps, "sampler": args.sampler, "obs": "state", "ckpt": args.ckpt, "world_model": args.wm_ckpt})

    with open(os.path.join(output_path, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
        writer.writeheader()
        for m in metrics:
            writer.writerow(m)


if __name__ == "__main__":
    main()
