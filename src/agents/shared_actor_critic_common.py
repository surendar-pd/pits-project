from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class SharedActorCriticNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        logits = self.policy_head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values


def save_actor_critic_checkpoint(
    *,
    path: str | Path,
    network: SharedActorCriticNetwork,
    optimizer: torch.optim.Optimizer,
    obs_dim: int,
    action_dim: int,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "network": network.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def load_actor_critic_network(
    path: str | Path,
    device: torch.device,
) -> tuple[SharedActorCriticNetwork, int, int]:
    checkpoint = torch.load(path, map_location=device)
    obs_dim = int(checkpoint["obs_dim"])
    action_dim = int(checkpoint["action_dim"])
    network = SharedActorCriticNetwork(obs_dim=obs_dim, action_dim=action_dim)
    network.load_state_dict(checkpoint["network"])
    network.to(device)
    network.eval()
    return network, obs_dim, action_dim
