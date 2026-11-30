import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import zarr
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from tqdm.auto import tqdm

from diffusion_policy.dataset import (
    ACTION_HORIZON,
    OBS_HORIZON,
    PRED_HORIZON,
    PushTImageDataset,
    PushTStateDataset,
    download_dataset,
)
from diffusion_policy.flow_matching import fm_loss
from diffusion_policy.policy import build_nets, get_device, obs_cond


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", choices=["state", "image"], default="state")
    # ddpm: the network predicts the noise (original Diffusion Policy)
    # fm: the network predicts the flow-matching velocity (see flow_matching.py)
    parser.add_argument("--method", choices=["ddpm", "fm"], default="ddpm")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0)
    # on macOS each worker gets its own copy of the dataset (2.8 GB of images),
    # so the data is loaded in the main process there by default
    parser.add_argument("--workers", type=int, default=None)
    # also save the EMA weights every N epochs
    parser.add_argument("--save-every", type=int, default=0)
    # train on the first N demonstration episodes only (the official config uses 90)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    suffix = "_fm" if args.method == "fm" else ""
    out = args.out or f"pusht_{args.obs}{suffix}.ckpt"
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    device = get_device()
    print(f"device: {device}")

    if args.obs == "image":
        dataset_cls, batch_size, num_workers = PushTImageDataset, 64, 4
    else:
        dataset_cls, batch_size, num_workers = PushTStateDataset, 256, 1
    if sys.platform == "darwin":
        num_workers = 0
    if args.workers is not None:
        num_workers = args.workers
    dataset = dataset_cls(
        dataset_path=download_dataset(),
        pred_horizon=PRED_HORIZON,
        obs_horizon=OBS_HORIZON,
        action_horizon=ACTION_HORIZON,
    )
    if args.max_episodes is not None:
        # keep the windows of the first episodes only; the normalization stats
        # stay those of the full dataset, so all variants share the same scaling
        episode_ends = zarr.open(download_dataset(), "r")["meta"]["episode_ends"][:]
        n_keep = min(args.max_episodes, len(episode_ends))
        keep = np.where(dataset.indices[:, 0] < episode_ends[n_keep - 1])[0]
        dataset = torch.utils.data.Subset(dataset, keep)
        print(f"training on {n_keep}/{len(episode_ends)} episodes")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        # pinned memory only speeds up copies to a CUDA GPU
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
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

                    if args.method == "fm":
                        loss = fm_loss(nets["noise_pred_net"], naction, cond)
                    else:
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

            epoch = epoch_idx + 1
            if args.save_every and epoch % args.save_every == 0:
                # save the EMA weights, then put the training weights back
                ema.store(nets.parameters())
                ema.copy_to(nets.parameters())
                torch.save(nets.state_dict(), out.removesuffix(".ckpt") + f"_ep{epoch:04d}.ckpt")
                ema.restore(nets.parameters())

    ema.copy_to(nets.parameters())
    torch.save(nets.state_dict(), out)


if __name__ == "__main__":
    main()
