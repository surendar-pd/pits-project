from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.shared_actor_critic_common import SharedActorCriticNetwork, save_actor_critic_checkpoint
from src.envs.make_env import make_grid4x4_env
from src.utils.logging_utils import save_records_to_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a shared-policy actor-critic baseline across all 4x4 intersections.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--model-path", default="results/models/shared_a2c_grid4x4.pt")
    parser.add_argument("--train-log", default="results/logs/shared_a2c/shared_a2c_train_history.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.sumo_seed)
    np.random.seed(args.sumo_seed)
    torch.manual_seed(args.sumo_seed)

    device = torch.device("cpu")

    bootstrap_env = make_grid4x4_env(num_seconds=args.num_seconds, sumo_seed=args.sumo_seed)
    bootstrap_obs = bootstrap_env.reset(seed=args.sumo_seed)
    first_ts = bootstrap_env.ts_ids[0]
    obs_dim = int(bootstrap_obs[first_ts].shape[0])
    action_dim = int(bootstrap_env.action_spaces(first_ts).n)
    bootstrap_env.close()

    network = SharedActorCriticNetwork(obs_dim=obs_dim, action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)

    episode_records: list[dict] = []

    for episode in range(args.episodes):
        env = make_grid4x4_env(num_seconds=args.num_seconds, sumo_seed=args.sumo_seed + episode)
        obs = env.reset(seed=args.sumo_seed + episode)
        episode_reward = 0.0
        episode_steps = 0
        actor_loss_total = 0.0
        critic_loss_total = 0.0
        entropy_total = 0.0
        update_count = 0

        while True:
            actions: dict[str, int] = {}
            obs_batch = np.stack([np.asarray(obs[ts_id], dtype=np.float32) for ts_id in env.ts_ids])
            obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
            logits, values = network(obs_tensor)
            dist = Categorical(logits=logits)
            sampled_actions = dist.sample()
            log_probs = dist.log_prob(sampled_actions)
            entropies = dist.entropy()

            for index, ts_id in enumerate(env.ts_ids):
                actions[ts_id] = int(sampled_actions[index].item())

            next_obs, rewards, dones, _info = env.step(actions)
            rewards_batch = np.asarray([float(rewards[ts_id]) for ts_id in env.ts_ids], dtype=np.float32)
            next_obs_batch = np.stack([np.asarray(next_obs[ts_id], dtype=np.float32) for ts_id in env.ts_ids])
            rewards_tensor = torch.as_tensor(rewards_batch, dtype=torch.float32, device=device)
            next_obs_tensor = torch.as_tensor(next_obs_batch, dtype=torch.float32, device=device)
            done_tensor = torch.full_like(rewards_tensor, float(dones["__all__"]))

            with torch.no_grad():
                _next_logits, next_values = network(next_obs_tensor)
                td_target = rewards_tensor + args.gamma * (1.0 - done_tensor) * next_values

            advantages = td_target - values
            actor_loss = -(log_probs * advantages.detach()).mean()
            critic_loss = torch.nn.functional.mse_loss(values, td_target)
            entropy_bonus = entropies.mean()
            loss = actor_loss + args.value_coef * critic_loss - args.entropy_coef * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), args.max_grad_norm)
            optimizer.step()

            obs = next_obs
            episode_steps += 1
            episode_reward += float(np.mean(list(rewards.values())))
            actor_loss_total += float(actor_loss.item())
            critic_loss_total += float(critic_loss.item())
            entropy_total += float(entropy_bonus.item())
            update_count += 1

            if dones["__all__"]:
                break

        env.close()

        mean_reward = episode_reward / max(episode_steps, 1)
        episode_records.append(
            {
                "episode": episode + 1,
                "mean_reward": mean_reward,
                "actor_loss": actor_loss_total / max(update_count, 1),
                "critic_loss": critic_loss_total / max(update_count, 1),
                "entropy": entropy_total / max(update_count, 1),
                "steps": episode_steps,
            }
        )
        print(
            f"episode={episode + 1}/{args.episodes} "
            f"mean_reward={mean_reward:.6f} "
            f"actor_loss={actor_loss_total / max(update_count, 1):.6f} "
            f"critic_loss={critic_loss_total / max(update_count, 1):.6f} "
            f"entropy={entropy_total / max(update_count, 1):.6f}"
        )

    save_actor_critic_checkpoint(
        path=args.model_path,
        network=network,
        optimizer=optimizer,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )
    save_records_to_csv(episode_records, args.train_log)
    print(f"Saved shared A2C model to {args.model_path}")
    print(f"Saved training log to {args.train_log}")


if __name__ == "__main__":
    main()
