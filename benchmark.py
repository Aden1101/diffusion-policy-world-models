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

from dataset import (
    ACTION_DIM,
    OBS_HORIZON,
    PRED_HORIZON,
    download_dataset,
    load_stats,
    normalize_data,
    unnormalize_data,
)
from policy import build_nets, get_device, load_weights, obs_cond
from pusht_env import PushTEnv, PushTImageEnv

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
    parser.add_argument("--sampler", choices=["DDPM", "DDIM"], default="DDPM")
    parser.add_argument("--num-inference-steps", type=int, default=100)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")

    ckpt_path = args.ckpt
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
    metrics = [] # metrics for each episode
    for episode in range(args.num_episodes):
        seed = args.start_seed + episode
        torch.manual_seed(seed)
        np.random.seed(seed)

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



        env = PushTImageEnv() if args.obs == "image" else PushTEnv()
        env.seed(seed)
        obs, info = env.reset()

        # keep a queue of the last obs_horizon observations
        obs_deque = collections.deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON)
        if episode == args.num_episodes-1 :
            imgs = [env.render(mode="rgb_array")]
        else :
            imgs = None
        rewards = list()
        done = False
        success = False # whether the episode is really successful
        step_idx = 0
        latencies = [] # latencies of each step

        with tqdm(total=args.max_steps, desc="Eval") as pbar:
            while not done and not success:
                B = 1
                nobs = normalize_obs(obs_deque, args.obs, stats, device)

                with torch.no_grad():
                    sync(device)
                    t0 = time.perf_counter()
                    cond = obs_cond(nets, args.obs, nobs)

                    # initialize action from Gaussian noise
                    naction = torch.randn((B, PRED_HORIZON, ACTION_DIM), device=device)

                    noise_scheduler.set_timesteps(num_inference_steps)

                    for k in noise_scheduler.timesteps:
                        noise_pred = nets["noise_pred_net"](
                            sample=naction, timestep=k, global_cond=cond
                        )

                        # inverse diffusion step (remove noise)
                        naction = noise_scheduler.step(
                            model_output=noise_pred, timestep=k, sample=naction
                        ).prev_sample

                # (pred_horizon, action_dim)
                naction = naction.detach().to("cpu").numpy()[0]
                action_pred = unnormalize_data(naction, stats=stats["action"])

                # only take action_horizon number of actions
                start = OBS_HORIZON - 1
                end = start + action_horizon
                action = action_pred[start:end, :]

                sync(device)
                latencies.append(time.perf_counter() - t0)
                latency_ms = 1000*np.mean(latencies)

                # execute action_horizon number of steps without replanning
                for i in range(len(action)):
                    obs, reward, success, _, info = env.step(action[i])
                    obs_deque.append(obs)
                    rewards.append(reward)
                    if imgs is not None:
                        imgs.append(env.render(mode="rgb_array"))

                    step_idx += 1
                    pbar.update(1)
                    pbar.set_postfix(reward=reward)
                    if step_idx > args.max_steps:
                        done = True
                    if done or success:
                        break

        # maximum target coverage reached during the episode
        print("Score: ", max(rewards))
        if imgs is not None:
            imageio.mimsave(os.path.join(output_path, "video.mp4"), imgs, fps=10)
        metrics.append({"seed": seed, "success": success, "episode_length": step_idx, "latency_ms": latency_ms, "score": max(rewards), "action_horizon": action_horizon, "num_inference_steps": num_inference_steps, "sampler": args.sampler, "obs": args.obs, "ckpt": ckpt_path})
    
    with open(os.path.join(output_path, "metrics.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
            writer.writeheader()
            for m in metrics:
                writer.writerow(m)

if __name__ == "__main__":
    main()
