import argparse
import collections
import os
import csv

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import gdown
import imageio.v2 as imageio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from tqdm.auto import tqdm
import time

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
from diffusion_policy.pusht_env import PushTEnv, PushTImageEnv

# checkpoints released by the authors, trained for 100 epochs
PRETRAINED = {
    "state": ("pusht_state_100ep.ckpt", "1mHDr_DEZSdiGo9yecL50BBQYzR8Fjhl_&confirm=t"),
    "image": ("pusht_vision_100ep.ckpt", "1XKpfNSlwYMGaF5CncoFaLKCDTWoLAHf1&confirm=t"),
}

def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()  

def normalize_obs(obs_deque, obs_type, stats, device):
    # stack the last obs_horizon observations and add a batch dimension
    if obs_type == "image":
        # images are already in [0,1]
        image = np.stack([x["image"] for x in obs_deque])
        agent_pos = np.stack([x["agent_pos"] for x in obs_deque])
        nobs = {
            "image": image,
            "agent_pos": normalize_data(agent_pos, stats=stats["agent_pos"]),
        }
    else:
        nobs = {"obs": normalize_data(np.stack(obs_deque), stats=stats["obs"])}
    return {
        k: torch.from_numpy(v).to(device, dtype=torch.float32).unsqueeze(0)
        for k, v in nobs.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", choices=["state", "image"], default="state")
    parser.add_argument("--ckpt", default=None)
    # seeds 0-200 are used for the demonstration dataset
    # FM needs a checkpoint trained with train.py --method fm;
    # --num-inference-steps is then the number of Euler steps
    parser.add_argument("--sampler", choices=["DDPM", "DDIM", "FM"], default="DDPM")
    parser.add_argument("--num-inference-steps", type=int, default=100)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--output-dir", type=str, default="results/sim")
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")

    ckpt_path = args.ckpt
    if args.sampler == "FM" and ckpt_path is None:
        parser.error("--sampler FM needs --ckpt (a model trained with train.py --method fm)")
    if ckpt_path is None:
        ckpt_path, gdrive_id = PRETRAINED[args.obs]
        if not os.path.isfile(ckpt_path):
            gdown.download(id=gdrive_id, output=ckpt_path, quiet=False)

    # one folder per (checkpoint, configuration)
    ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
    name = f"{ckpt_name}_{args.obs}_{args.sampler}_{args.num_inference_steps}_{args.action_horizon}_{args.num_episodes}_{args.max_steps}_{args.start_seed}"
    output_path = os.path.join(args.output_dir, name)
    os.makedirs(output_path, exist_ok=True)

    stats = load_stats(download_dataset())

    nets = build_nets(args.obs).to(device)
    load_weights(nets, ckpt_path, device)
    nets.eval()

    num_diffusion_iters = 100
    num_inference_steps = args.num_inference_steps
    action_horizon = args.action_horizon
    torch.manual_seed(args.start_seed)
    np.random.seed(args.start_seed)

    if args.sampler == "DDPM":
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_diffusion_iters,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
    elif args.sampler == "DDIM":
        noise_scheduler = DDIMScheduler(
            num_train_timesteps=num_diffusion_iters,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
    if args.sampler != "FM":
        noise_scheduler.set_timesteps(num_inference_steps)

    def predict_actions(obs_deques):
        # one denoising for a batch of environments
        # returns the actions to execute, (B, action_horizon, action_dim), in env units
        nobs_list = [normalize_obs(d, args.obs, stats, device) for d in obs_deques]
        nobs = {k: torch.cat([n[k] for n in nobs_list]) for k in nobs_list[0]}
        B = len(obs_deques)
        with torch.no_grad():
            cond = obs_cond(nets, args.obs, nobs)

            if args.sampler == "FM":
                # Euler integration of the velocity field, noise -> action
                naction = euler_sample(
                    nets["noise_pred_net"], cond, (B, PRED_HORIZON, ACTION_DIM),
                    num_inference_steps, device,
                )
            else:
                # initialize action from Gaussian noise
                naction = torch.randn((B, PRED_HORIZON, ACTION_DIM), device=device)

                for k in noise_scheduler.timesteps:
                    noise_pred = nets["noise_pred_net"](
                        sample=naction, timestep=k, global_cond=cond
                    )

                    # inverse diffusion step (remove noise)
                    naction = noise_scheduler.step(
                        model_output=noise_pred, timestep=k, sample=naction
                    ).prev_sample

        # (B, pred_horizon, action_dim)
        naction = naction.detach().to("cpu").numpy()
        action_pred = unnormalize_data(naction, stats=stats["action"])

        # only take action_horizon number of actions
        start = OBS_HORIZON - 1
        end = start + action_horizon
        return action_pred[:, start:end, :]

    # all episodes run at the same time, one environment per seed
    n = args.num_episodes
    seeds = [args.start_seed + episode for episode in range(n)]
    envs, obs_deques = [], []
    # states and actions of every episode, saved for the world model
    traj_states, traj_actions = [], []
    for seed in seeds:
        env = PushTImageEnv() if args.obs == "image" else PushTEnv()
        env.seed(seed)
        obs, info = env.reset()
        envs.append(env)
        # keep a queue of the last obs_horizon observations
        obs_deques.append(collections.deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON))
        # the 5-number state, also for the image environment
        traj_states.append([PushTEnv._get_obs(env)])
        traj_actions.append([])
    rewards = [[] for _ in range(n)]
    done = [False] * n
    success = [False] * n  # whether the episode is really successful
    step_idx = [0] * n
    imgs = [envs[-1].render(mode="rgb_array")]  # video of the last episode

    with tqdm(total=args.max_steps, desc="Eval") as pbar:
        while not all(done[i] or success[i] for i in range(n)):
            active = [i for i in range(n) if not (done[i] or success[i])]
            actions = predict_actions([obs_deques[i] for i in active])

            # execute action_horizon number of steps without replanning
            for j, i in enumerate(active):
                for action in actions[j]:
                    obs, reward, success[i], _, info = envs[i].step(action)
                    obs_deques[i].append(obs)
                    rewards[i].append(reward)
                    traj_states[i].append(PushTEnv._get_obs(envs[i]))
                    traj_actions[i].append(action)
                    if i == n - 1:
                        imgs.append(envs[i].render(mode="rgb_array"))

                    step_idx[i] += 1
                    if step_idx[i] > args.max_steps:
                        done[i] = True
                    if done[i] or success[i]:
                        break

            pbar.update(min(action_horizon, pbar.total - pbar.n))
            pbar.set_postfix(active=len(active))

    imageio.mimsave(os.path.join(output_path, "video.mp4"), imgs, fps=10)

    # same format as the demonstrations: action a[t] is sent from state s[t]
    # the last state of an episode gets a copy of the previous action, never used
    # by the world model since it does not lead to any state
    states = np.concatenate([np.array(s) for s in traj_states])
    actions = np.concatenate([np.array(a + a[-1:]) for a in traj_actions])
    episode_ends = np.cumsum([len(s) for s in traj_states])
    np.savez_compressed(
        os.path.join(output_path, "trajectories.npz"),
        states=states.astype(np.float32),
        actions=actions.astype(np.float32),
        episode_ends=episode_ends,
        seeds=np.array(seeds),
    )

    # latency of one decision for a single robot (batch of 1),
    # the first 2 runs are a warm-up and are not counted
    latencies = []
    for run in range(12):
        sync(device)
        t0 = time.perf_counter()
        predict_actions([obs_deques[0]])
        sync(device)
        if run >= 2:
            latencies.append(time.perf_counter() - t0)
    latency_ms = 1000 * np.mean(latencies)

    metrics = []  # metrics for each episode
    for i, seed in enumerate(seeds):
        # maximum target coverage reached during the episode
        print(f"seed {seed} score: {max(rewards[i])}")
        metrics.append({"seed": seed, "success": success[i], "episode_length": step_idx[i], "latency_ms": latency_ms, "score": max(rewards[i]), "action_horizon": action_horizon, "num_inference_steps": num_inference_steps, "sampler": args.sampler, "obs": args.obs, "ckpt": ckpt_path})

    with open(os.path.join(output_path, "metrics.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
            writer.writeheader()
            for m in metrics:
                writer.writerow(m)

if __name__ == "__main__":
    main()
