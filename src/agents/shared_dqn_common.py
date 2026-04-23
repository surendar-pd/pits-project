from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: float


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.buffer: deque[Transition] = deque(maxlen=capacity)

    def add(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


def select_actions(
    q_network: QNetwork,
    obs_dict: dict[str, np.ndarray],
    ts_ids: list[str],
    epsilon: float,
    action_dim: int,
    device: torch.device,
) -> dict[str, int]:
    actions: dict[str, int] = {}
    for ts_id in ts_ids:
        if random.random() < epsilon:
            actions[ts_id] = random.randrange(action_dim)
            continue
        obs_tensor = torch.as_tensor(obs_dict[ts_id], dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            q_values = q_network(obs_tensor)
        actions[ts_id] = int(torch.argmax(q_values, dim=1).item())
    return actions


def save_checkpoint(
    *,
    path: str | Path,
    q_network: QNetwork,
    target_network: QNetwork,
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
            "q_network": q_network.state_dict(),
            "target_network": target_network.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def load_q_network(path: str | Path, device: torch.device) -> tuple[QNetwork, int, int]:
    checkpoint = torch.load(path, map_location=device)
    obs_dim = int(checkpoint["obs_dim"])
    action_dim = int(checkpoint["action_dim"])
    q_network = QNetwork(obs_dim=obs_dim, action_dim=action_dim)
    q_network.load_state_dict(checkpoint["q_network"])
    q_network.to(device)
    q_network.eval()
    return q_network, obs_dim, action_dim
