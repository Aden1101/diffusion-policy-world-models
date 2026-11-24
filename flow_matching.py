"""Flow matching for the action sequence (rectified flow / conditional OT path).

Path from noise to data, with t in [0, 1]:
    x_0 ~ N(0, I)          (noise)
    x_1 = normalized action sequence from the dataset
    x_t = (1 - t) x_0 + t x_1
The network predicts the velocity v(x_t, t | obs), trained to match the
conditional target dx_t/dt = x_1 - x_0 with an MSE loss. Sampling integrates
dx/dt = v from t = 0 (noise) to t = 1 (action) with explicit Euler steps.

The same ConditionalUnet1D is used as for DDPM; only its training target and
its time input change. The U-Net embeds the time with a sinusoidal embedding
designed for integer diffusion steps, so t is fed as t * TIME_SCALE, i.e. on
the same [0, 100] range as the DDPM timesteps.
"""

import torch
import torch.nn as nn

TIME_SCALE = 100.0


def fm_loss(net, naction, cond):
    """Flow-matching loss for a batch of normalized actions (B, T, action_dim)."""
    B = naction.shape[0]
    noise = torch.randn_like(naction)
    t = torch.rand(B, device=naction.device)
    t_ = t[:, None, None]
    x_t = (1 - t_) * noise + t_ * naction
    target = naction - noise
    v_pred = net(x_t, t * TIME_SCALE, global_cond=cond)
    return nn.functional.mse_loss(v_pred, target)


@torch.no_grad()
def euler_sample(net, cond, shape, num_steps, device, clip=True):
    """Integrate the learned velocity field from noise to an action sequence.

    shape: (B, T, action_dim). num_steps: number of Euler steps (network calls).
    """
    x = torch.randn(shape, device=device)
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = torch.full((shape[0],), i * dt, device=device)
        x = x + dt * net(x, t * TIME_SCALE, global_cond=cond)
    # actions are normalized to [-1, 1] in the dataset, as with DDPM's clip_sample
    return x.clamp(-1, 1) if clip else x
