import argparse
import collections
import os

import gdown
import imageio.v2 as imageio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from tqdm.auto import tqdm

from diffusion_policy.dataset import (
    ACTION_DIM,
    ACTION_HORIZON,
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
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--video", default="vis.mp4")
    args = parser.parse_args()

    device = get_device()
    print(f"device: {device}")

    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_path, gdrive_id = PRETRAINED[args.obs]
        if not os.path.isfile(ckpt_path):
            gdown.download(id=gdrive_id, output=ckpt_path, quiet=False)

    stats = load_stats(download_dataset())

    nets = build_nets(args.obs).to(device)
    load_weights(nets, ckpt_path, device)
    nets.eval()

    num_diffusion_iters = 100
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=num_diffusion_iters,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )

    env = PushTImageEnv() if args.obs == "image" else PushTEnv()
    env.seed(args.seed)
    obs, info = env.reset()

    # keep a queue of the last obs_horizon observations
    obs_deque = collections.deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON)
    imgs = [env.render(mode="rgb_array")]
    rewards = list()
    done = False
    step_idx = 0

    with tqdm(total=args.max_steps, desc="Eval") as pbar:
        while not done:
            B = 1
            nobs = normalize_obs(obs_deque, args.obs, stats, device)

            with torch.no_grad():
                cond = obs_cond(nets, args.obs, nobs)

                # initialize action from Gaussian noise
                naction = torch.randn((B, PRED_HORIZON, ACTION_DIM), device=device)

                noise_scheduler.set_timesteps(num_diffusion_iters)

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
            end = start + ACTION_HORIZON
            action = action_pred[start:end, :]

            # execute action_horizon number of steps without replanning
            for i in range(len(action)):
                obs, reward, done, _, info = env.step(action[i])
                obs_deque.append(obs)
                rewards.append(reward)
                imgs.append(env.render(mode="rgb_array"))

                step_idx += 1
                pbar.update(1)
                pbar.set_postfix(reward=reward)
                if step_idx > args.max_steps:
                    done = True
                if done:
                    break

    # maximum target coverage reached during the episode
    print("Score: ", max(rewards))
    imageio.mimsave(args.video, imgs, fps=10)


if __name__ == "__main__":
    main()
