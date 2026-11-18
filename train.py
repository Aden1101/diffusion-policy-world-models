import argparse

import numpy as np
import torch
import torch.nn as nn
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from tqdm.auto import tqdm

from dataset import (
    ACTION_DIM,
    ACTION_HORIZON,
    OBS_DIM,
    OBS_HORIZON,
    PRED_HORIZON,
    PushTStateDataset,
    download_dataset,
)
from model import ConditionalUnet1D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--out", default="pusht_state.ckpt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PushTStateDataset(
        dataset_path=download_dataset(),
        pred_horizon=PRED_HORIZON,
        obs_horizon=OBS_HORIZON,
        action_horizon=ACTION_HORIZON,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=256,
        num_workers=1,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
    )

    noise_pred_net = ConditionalUnet1D(
        input_dim=ACTION_DIM,
        global_cond_dim=OBS_DIM * OBS_HORIZON,
    ).to(device)

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        # the choice of beta schedule has big impact on performance
        beta_schedule="squaredcos_cap_v2",
        # clip output to [-1,1] to improve stability
        clip_sample=True,
        # the network predicts noise (instead of denoised action)
        prediction_type="epsilon",
    )

    # the EMA weights are the ones used for inference
    ema = EMAModel(parameters=noise_pred_net.parameters(), power=0.75)

    optimizer = torch.optim.AdamW(
        params=noise_pred_net.parameters(), lr=1e-4, weight_decay=1e-6
    )

    # cosine LR schedule with linear warmup, stepped every batch
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(dataloader) * args.epochs,
    )

    with tqdm(range(args.epochs), desc="Epoch") as tglobal:
        for epoch_idx in tglobal:
            epoch_loss = list()
            with tqdm(dataloader, desc="Batch", leave=False) as tepoch:
                for nbatch in tepoch:
                    # data is already normalized in the dataset
                    nobs = nbatch["obs"].to(device)
                    naction = nbatch["action"].to(device)
                    B = nobs.shape[0]

                    # observation as FiLM conditioning
                    # (B, obs_horizon * obs_dim)
                    obs_cond = nobs[:, :OBS_HORIZON, :].flatten(start_dim=1)

                    # sample noise to add to actions
                    noise = torch.randn(naction.shape, device=device)

                    # sample a diffusion iteration for each data point
                    timesteps = torch.randint(
                        0,
                        noise_scheduler.config.num_train_timesteps,
                        (B,),
                        device=device,
                    ).long()

                    # forward diffusion process
                    noisy_actions = noise_scheduler.add_noise(
                        naction, noise, timesteps
                    )

                    # predict the noise residual
                    noise_pred = noise_pred_net(
                        noisy_actions, timesteps, global_cond=obs_cond
                    )

                    loss = nn.functional.mse_loss(noise_pred, noise)

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    lr_scheduler.step()

                    ema.step(noise_pred_net.parameters())

                    loss_cpu = loss.item()
                    epoch_loss.append(loss_cpu)
                    tepoch.set_postfix(loss=loss_cpu)
            tglobal.set_postfix(loss=np.mean(epoch_loss))

    ema.copy_to(noise_pred_net.parameters())
    torch.save(noise_pred_net.state_dict(), args.out)


if __name__ == "__main__":
    main()
