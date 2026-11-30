import numpy as np
import torch
import torch.nn as nn
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.dataset import normalize_data
from diffusion_policy.model import ConditionalUnet1D
from world_model.dataset import (
    N_FUTURE,
    STATE_DIM,
    normalize_states,
    state5_to_state6,
    state6_to_state5,
    unnormalize_states,
)


class simpleMLP(nn.Module):
    def __init__(self, hidden_dim=512):
        """
        Really simple version of a world model
        """
        super().__init__()
        self.fc1 = nn.Linear(28, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 48)

        self.ReLU = nn.ReLU()

    def forward(self, x):  # x : (B,28) = (B,2,6) two states + (B,8,2) eight actions
        B = x.shape[0]
        last_state = x[:, 6:12]  # (B,6) last known state
        x = self.ReLU(self.fc1(x))
        x = self.ReLU(self.fc2(x))
        x = self.fc3(x)  # (B,48)

        # predict the displacement from the last known state
        return x.reshape(B, 8, 6) + last_state[:, None]  # (B,8,6)


def build_nets(model_type):
    nets = nn.ModuleDict()
    if model_type == "mlp":
        nets["noise_pred_net"] = simpleMLP()
    else:
        nets["noise_pred_net"] = ConditionalUnet1D(
        input_dim=6,
        global_cond_dim=28,
    )
    return nets


def load_world_model(path, device):
    ckpt = torch.load(path, map_location=device)
    nets = build_nets(ckpt["model"]).to(device)
    nets.load_state_dict(ckpt["state_dict"])
    nets.eval()
    stats = {
        k: {m: v.cpu().numpy() for m, v in s.items()} for k, s in ckpt["stats"].items()
    }
    return nets, ckpt["model"], stats


@torch.no_grad()
def predict_states(nets, model_type, stats, past_states, actions, num_inference_steps=10):
    # past_states (B,2,5) and actions (B,8,2) in env units
    # returns the next 8 states (B,8,5) in env units, angle in (-pi, pi]
    device = next(nets.parameters()).device
    B = len(past_states)
    past = normalize_states(state5_to_state6(past_states), stats)
    acts = normalize_data(np.asarray(actions, dtype=np.float32), stats["action"])
    cond = np.concatenate([past.reshape(B, -1), acts.reshape(B, -1)], axis=1)
    cond = torch.from_numpy(cond.astype(np.float32)).to(device)

    net = nets["noise_pred_net"]
    if model_type == "mlp":
        nstates = net(cond)
    else:
        scheduler = DDIMScheduler(
            num_train_timesteps=100,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        scheduler.set_timesteps(num_inference_steps)
        nstates = torch.randn((B, N_FUTURE, STATE_DIM), device=device)
        for k in scheduler.timesteps:
            noise_pred = net(nstates, k, global_cond=cond)
            nstates = scheduler.step(noise_pred, k, nstates).prev_sample

    return state6_to_state5(unnormalize_states(nstates.cpu().numpy(), stats))
