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
    parser = argparse.ArgumentParser(description="Train a shared-policy PPO baseline across all 4x4 intersections.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--model-path", default="results/models/shared_ppo_grid4x4.pt")
    parser.add_argument("--train-log", default="results/logs/shared_ppo/shared_ppo_train_history.csv")
    return parser.parse_args()


def compute_gae(
    rewards: list[float],
    values: list[float],
    next_values: list[float],
    dones: list[float],
    gamma: float,
    gae_lambda: float,
) -> tuple[list[float], list[float]]:
    advantages = [0.0] * len(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - dones[t]) - values[t]
        gae = delta + gamma * gae_lambda * (1.0 - dones[t]) * gae
        advantages[t] = gae
    returns = [adv + value for adv, value in zip(advantages, values)]
    return advantages, returns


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
        trajectories = {
            ts_id: {
                "obs": [],
                "actions": [],
                "log_probs": [],
                "values": [],
                "rewards": [],
                "dones": [],
                "next_values": [],
            }
            for ts_id in env.ts_ids
        }
        episode_reward = 0.0
        episode_steps = 0

        while True:
            obs_batch = np.stack([np.asarray(obs[ts_id], dtype=np.float32) for ts_id in env.ts_ids])
            obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits, values = network(obs_tensor)
            dist = Categorical(logits=logits)
            actions_tensor = dist.sample()
            log_probs_tensor = dist.log_prob(actions_tensor)

            actions = {ts_id: int(actions_tensor[idx].item()) for idx, ts_id in enumerate(env.ts_ids)}
            next_obs, rewards, dones, _info = env.step(actions)

            next_obs_batch = np.stack([np.asarray(next_obs[ts_id], dtype=np.float32) for ts_id in env.ts_ids])
            next_obs_tensor = torch.as_tensor(next_obs_batch, dtype=torch.float32, device=device)
            with torch.no_grad():
                _next_logits, next_values_tensor = network(next_obs_tensor)

            done_value = float(dones["__all__"])
            for idx, ts_id in enumerate(env.ts_ids):
                trajectories[ts_id]["obs"].append(obs_batch[idx])
                trajectories[ts_id]["actions"].append(int(actions_tensor[idx].item()))
                trajectories[ts_id]["log_probs"].append(float(log_probs_tensor[idx].item()))
                trajectories[ts_id]["values"].append(float(values[idx].item()))
                trajectories[ts_id]["rewards"].append(float(rewards[ts_id]))
                trajectories[ts_id]["dones"].append(done_value)
                trajectories[ts_id]["next_values"].append(float(next_values_tensor[idx].item()))

            obs = next_obs
            episode_steps += 1
            episode_reward += float(np.mean(list(rewards.values())))

            if dones["__all__"]:
                break

        env.close()

        obs_records: list[np.ndarray] = []
        actions_records: list[int] = []
        old_log_probs_records: list[float] = []
        returns_records: list[float] = []
        advantages_records: list[float] = []

        for ts_id in trajectories:
            advantages, returns = compute_gae(
                rewards=trajectories[ts_id]["rewards"],
                values=trajectories[ts_id]["values"],
                next_values=trajectories[ts_id]["next_values"],
                dones=trajectories[ts_id]["dones"],
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            obs_records.extend(trajectories[ts_id]["obs"])
            actions_records.extend(trajectories[ts_id]["actions"])
            old_log_probs_records.extend(trajectories[ts_id]["log_probs"])
            returns_records.extend(returns)
            advantages_records.extend(advantages)

        obs_tensor = torch.as_tensor(np.stack(obs_records), dtype=torch.float32, device=device)
        actions_tensor = torch.as_tensor(actions_records, dtype=torch.int64, device=device)
        old_log_probs_tensor = torch.as_tensor(old_log_probs_records, dtype=torch.float32, device=device)
        returns_tensor = torch.as_tensor(returns_records, dtype=torch.float32, device=device)
        advantages_tensor = torch.as_tensor(advantages_records, dtype=torch.float32, device=device)
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std(unbiased=False) + 1e-8)

        actor_loss_total = 0.0
        critic_loss_total = 0.0
        entropy_total = 0.0
        batch_updates = 0
        total_samples = obs_tensor.shape[0]

        for _ in range(args.update_epochs):
            permutation = torch.randperm(total_samples, device=device)
            for start in range(0, total_samples, args.minibatch_size):
                indices = permutation[start : start + args.minibatch_size]
                batch_obs = obs_tensor[indices]
                batch_actions = actions_tensor[indices]
                batch_old_log_probs = old_log_probs_tensor[indices]
                batch_returns = returns_tensor[indices]
                batch_advantages = advantages_tensor[indices]

                logits, values = network(batch_obs)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                ratios = torch.exp(new_log_probs - batch_old_log_probs)
                unclipped = ratios * batch_advantages
                clipped = torch.clamp(ratios, 1.0 - args.clip_range, 1.0 + args.clip_range) * batch_advantages
                actor_loss = -torch.min(unclipped, clipped).mean()
                critic_loss = torch.nn.functional.mse_loss(values, batch_returns)
                loss = actor_loss + args.value_coef * critic_loss - args.entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), args.max_grad_norm)
                optimizer.step()

                actor_loss_total += float(actor_loss.item())
                critic_loss_total += float(critic_loss.item())
                entropy_total += float(entropy.item())
                batch_updates += 1

        mean_reward = episode_reward / max(episode_steps, 1)
        episode_records.append(
            {
                "episode": episode + 1,
                "mean_reward": mean_reward,
                "actor_loss": actor_loss_total / max(batch_updates, 1),
                "critic_loss": critic_loss_total / max(batch_updates, 1),
                "entropy": entropy_total / max(batch_updates, 1),
                "steps": episode_steps,
            }
        )
        print(
            f"episode={episode + 1}/{args.episodes} "
            f"mean_reward={mean_reward:.6f} "
            f"actor_loss={actor_loss_total / max(batch_updates, 1):.6f} "
            f"critic_loss={critic_loss_total / max(batch_updates, 1):.6f} "
            f"entropy={entropy_total / max(batch_updates, 1):.6f}"
        )

    save_actor_critic_checkpoint(
        path=args.model_path,
        network=network,
        optimizer=optimizer,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )
    save_records_to_csv(episode_records, args.train_log)
    print(f"Saved shared PPO model to {args.model_path}")
    print(f"Saved training log to {args.train_log}")


if __name__ == "__main__":
    main()
