from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.envs.make_env import make_grid4x4_env


class CentralizedGrid4x4Env(gym.Env):
    """Joint-control Gymnasium wrapper over the multi-intersection SUMO environment.

    One policy controls all intersections at once.
    - Observation: concatenated per-intersection observations
    - Action: MultiDiscrete, one discrete phase choice per intersection
    - Reward: mean of per-intersection rewards
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        use_gui: bool = False,
        num_seconds: int = 600,
        delta_time: int = 5,
        yellow_time: int = 3,
        min_green: int = 5,
        max_green: int = 60,
        reward_fn: str = "diff-waiting-time",
        sumo_seed: int | str = 42,
        out_csv_name: str | None = None,
    ) -> None:
        super().__init__()
        self._env_kwargs = dict(
            use_gui=use_gui,
            num_seconds=num_seconds,
            delta_time=delta_time,
            yellow_time=yellow_time,
            min_green=min_green,
            max_green=max_green,
            reward_fn=reward_fn,
            sumo_seed=sumo_seed,
            out_csv_name=out_csv_name,
        )
        self.env = make_grid4x4_env(**self._env_kwargs)
        self.ts_ids = list(self.env.ts_ids)
        first_obs_space = self.env.observation_spaces(self.ts_ids[0])
        first_action_space = self.env.action_spaces(self.ts_ids[0])
        self._obs_dim = int(np.prod(first_obs_space.shape))

        self.observation_space = spaces.Box(
            low=np.tile(first_obs_space.low, len(self.ts_ids)),
            high=np.tile(first_obs_space.high, len(self.ts_ids)),
            dtype=np.float32,
        )
        self.action_space = spaces.MultiDiscrete([first_action_space.n] * len(self.ts_ids))

    def _flatten_obs(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([obs_dict[ts_id].astype(np.float32) for ts_id in self.ts_ids], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        del options
        obs_dict = self.env.reset(seed=seed)
        return self._flatten_obs(obs_dict), {}

    def step(self, action: np.ndarray | list[int]) -> tuple[np.ndarray, float, bool, bool, dict]:
        if isinstance(action, np.ndarray):
            action = action.tolist()
        action_dict = {ts_id: int(a) for ts_id, a in zip(self.ts_ids, action)}
        obs_dict, rewards, dones, info = self.env.step(action_dict)
        observation = self._flatten_obs(obs_dict)
        reward = float(np.mean(list(rewards.values())))
        terminated = False
        truncated = bool(dones["__all__"])
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        self.env.close()
