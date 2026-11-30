import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from tqdm.auto import tqdm

from diffusion_policy.policy import get_device
from world_model.model import build_nets
from world_model.dataset import make_datasets


def compute_loss(nets, model_type, noise_scheduler, batch, device, generator=None):
    cond = batch["cond"].to(device)
    target = batch["target"].to(device)
    net = nets["noise_pred_net"]
    if model_type == "mlp":
        # the MLP predicts the next states directly
        return nn.functional.mse_loss(net(cond), target)

    # the U-Net predicts the noise added to the next states
    noise = torch.randn(target.shape, generator=generator).to(device)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (target.shape[0],),
        generator=generator,
    ).to(device)
    noisy_target = noise_scheduler.add_noise(target, noise, timesteps)
    noise_pred = net(noisy_target, timesteps, global_cond=cond)
    return nn.functional.mse_loss(noise_pred, noise)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "unet"], default="mlp")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    # result folders (or trajectories.npz files) of benchmark.py, added to the demos
    parser.add_argument("--trajectories", nargs="*", default=[])
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.out or f"checkpoints/wm_{args.model}.ckpt"
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    device = get_device()
    print(f"device: {device}")

    # same validation episodes for every model
    train_set, val_set, stats = make_datasets(trajectories=args.trajectories)
    print(f"{len(train_set)} train windows, {len(val_set)} val windows")
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=args.batch_size)

    nets = build_nets(args.model).to(device)

    # same noise schedule as the policy
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )

    ema = EMAModel(parameters=nets.parameters(), power=0.75)
    optimizer = torch.optim.AdamW(
        params=nets.parameters(), lr=args.lr, weight_decay=1e-6
    )
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(train_loader) * args.epochs,
    )

    history = {"train": [], "val": []}
    with tqdm(range(args.epochs), desc="Epoch") as tglobal:
        for _ in tglobal:
            train_losses = []
            for batch in tqdm(train_loader, desc="Batch", leave=False):
                loss = compute_loss(nets, args.model, noise_scheduler, batch, device)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()
                ema.step(nets.parameters())
                train_losses.append(loss.item())

            # validation with the EMA weights and the same noise at every epoch
            ema.store(nets.parameters())
            ema.copy_to(nets.parameters())
            generator = torch.Generator().manual_seed(0)
            val_losses, val_sizes = [], []
            with torch.no_grad():
                for batch in val_loader:
                    loss = compute_loss(
                        nets, args.model, noise_scheduler, batch, device, generator
                    )
                    val_losses.append(loss.item())
                    val_sizes.append(len(batch["target"]))
            ema.restore(nets.parameters())

            history["train"].append(float(np.mean(train_losses)))
            history["val"].append(float(np.average(val_losses, weights=val_sizes)))
            tglobal.set_postfix(train=history["train"][-1], val=history["val"][-1])

    ema.copy_to(nets.parameters())
    torch.save(
        {
            "model": args.model,
            "state_dict": nets.state_dict(),
            # the imagined rollout needs the normalization of the training data
            "stats": {
                k: {m: torch.from_numpy(v) for m, v in s.items()}
                for k, s in stats.items()
            },
            "history": history,
            "trajectories": args.trajectories,
        },
        out,
    )


if __name__ == "__main__":
    main()
