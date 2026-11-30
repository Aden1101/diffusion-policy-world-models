import torch
import torch.nn as nn

from diffusion_policy.dataset import ACTION_DIM, AGENT_POS_DIM, OBS_DIM, OBS_HORIZON
from diffusion_policy.model import ConditionalUnet1D
from diffusion_policy.vision import VISION_FEATURE_DIM, get_resnet, replace_bn_with_gn


def get_device():
    # nvidia GPU, then mac GPU, then cpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_nets(obs_type):
    nets = nn.ModuleDict()
    if obs_type == "image":
        # BatchNorm does not work with EMA, GroupNorm is used instead
        nets["vision_encoder"] = replace_bn_with_gn(get_resnet("resnet18"))
        obs_dim = VISION_FEATURE_DIM + AGENT_POS_DIM
    else:
        obs_dim = OBS_DIM
    nets["noise_pred_net"] = ConditionalUnet1D(
        input_dim=ACTION_DIM,
        global_cond_dim=obs_dim * OBS_HORIZON,
    )
    return nets


def obs_cond(nets, obs_type, nobs):
    # nobs: dict of normalized tensors of shape (B, obs_horizon, ...)
    # returns the FiLM conditioning, (B, obs_horizon * obs_dim)
    if obs_type == "image":
        image = nobs["image"]
        features = nets["vision_encoder"](image.flatten(end_dim=1))
        features = features.reshape(*image.shape[:2], -1)
        obs = torch.cat([features, nobs["agent_pos"]], dim=-1)
    else:
        obs = nobs["obs"]
    return obs.flatten(start_dim=1)


def load_weights(nets, path, device):
    state_dict = torch.load(path, map_location=device)
    # the authors' state-based checkpoint only holds the U-Net weights
    if any(k.startswith("noise_pred_net.") for k in state_dict):
        nets.load_state_dict(state_dict)
    else:
        nets["noise_pred_net"].load_state_dict(state_dict)
