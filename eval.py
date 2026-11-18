import argparse
import collections
import os

import gdown
import imageio.v2 as imageio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from tqdm.auto import tqdm

from dataset import (
    ACTION_DIM,
    ACTION_HORIZON,
    OBS_DIM,
    OBS_HORIZON,
    PRED_HORIZON,
    PushTStateDataset,
    download_dataset,
    normalize_data,
    unnormalize_data,
)
from model import ConditionalUnet1D
from pusht_env import PushTEnv

# checkpoint released by the authors, trained for 100 epochs
PRETRAINED_PATH = "pusht_state_100ep.ckpt"
PRETRAINED_GDRIVE_ID = "1mHDr_DEZSdiGo9yecL50BBQYzR8Fjhl_&confirm=t"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    # seeds 0-200 are used for the demonstration dataset
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--video", default="vis.mp4")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_path = PRETRAINED_PATH
        if not os.path.isfile(ckpt_path):
            gdown.download(id=PRETRAINED_GDRIVE_ID, output=ckpt_path, quiet=False)

    # the dataset is only needed here for its normalization statistics
    stats = PushTStateDataset(
        dataset_path=download_dataset(),
        pred_horizon=PRED_HORIZON,
        obs_horizon=OBS_HORIZON,
        action_horizon=ACTION_HORIZON,
    ).stats

    noise_pred_net = ConditionalUnet1D(
        input_dim=ACTION_DIM,
        global_cond_dim=OBS_DIM * OBS_HORIZON,
    ).to(device)
    noise_pred_net.load_state_dict(torch.load(ckpt_path, map_location=device))
    noise_pred_net.eval()

    num_diffusion_iters = 100
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=num_diffusion_iters,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )

    env = PushTEnv()
    env.seed(args.seed)
    obs, info = env.reset()

    # keep a queue of the last obs_horizon observations
    obs_deque = collections.deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON)
    imgs = [env.render(mode="rgb_array")]
    rewards = list()
    done = False
    step_idx = 0

    with tqdm(total=args.max_steps, desc="Eval PushTStateEnv") as pbar:
        while not done:
            B = 1
            obs_seq = np.stack(obs_deque)
            nobs = normalize_data(obs_seq, stats=stats["obs"])
            nobs = torch.from_numpy(nobs).to(device, dtype=torch.float32)

            with torch.no_grad():
                # (B, obs_horizon * obs_dim)
                obs_cond = nobs.unsqueeze(0).flatten(start_dim=1)

                # initialize action from Gaussian noise
                naction = torch.randn((B, PRED_HORIZON, ACTION_DIM), device=device)

                noise_scheduler.set_timesteps(num_diffusion_iters)

                for k in noise_scheduler.timesteps:
                    noise_pred = noise_pred_net(
                        sample=naction, timestep=k, global_cond=obs_cond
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
