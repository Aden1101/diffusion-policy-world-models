import argparse

import numpy as np
import torch
import torch.nn as nn
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from tqdm.auto import tqdm

from dataset import (
    ACTION_HORIZON,
    OBS_HORIZON,
    PRED_HORIZON,
    PushTImageDataset,
    PushTStateDataset,
    download_dataset,
)
from policy import build_nets, obs_cond


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", choices=["state", "image"], default="state")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = args.out or f"pusht_{args.obs}.ckpt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.obs == "image":
        dataset_cls, batch_size, num_workers = PushTImageDataset, 64, 4
    else:
        dataset_cls, batch_size, num_workers = PushTStateDataset, 256, 1
    dataset = dataset_cls(
        dataset_path=download_dataset(),
        pred_horizon=PRED_HORIZON,
        obs_horizon=OBS_HORIZON,
        action_horizon=ACTION_HORIZON,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=True,
        persistent_workers=True,
    )

    nets = build_nets(args.obs).to(device)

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
    ema = EMAModel(parameters=nets.parameters(), power=0.75)

    optimizer = torch.optim.AdamW(
        params=nets.parameters(), lr=1e-4, weight_decay=1e-6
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
                    naction = nbatch.pop("action").to(device)
                    nobs = {k: v.to(device) for k, v in nbatch.items()}
                    B = naction.shape[0]

                    # the image encoder, if any, is trained end to end
                    cond = obs_cond(nets, args.obs, nobs)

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
                    noise_pred = nets["noise_pred_net"](
                        noisy_actions, timesteps, global_cond=cond
                    )

                    loss = nn.functional.mse_loss(noise_pred, noise)

                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    lr_scheduler.step()

                    ema.step(nets.parameters())

                    loss_cpu = loss.item()
                    epoch_loss.append(loss_cpu)
                    tepoch.set_postfix(loss=loss_cpu)
            tglobal.set_postfix(loss=np.mean(epoch_loss))

    ema.copy_to(nets.parameters())
    torch.save(nets.state_dict(), out)


if __name__ == "__main__":
    main()
