from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.shared_dqn_common import QNetwork, ReplayBuffer, Transition, save_checkpoint, select_actions
from src.envs.make_env import make_grid4x4_env
from src.utils.logging_utils import save_records_to_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a shared-policy Double DQN across all 4x4 intersections.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", type=int, default=42)
    parser.add_argument("--buffer-size", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target-update", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=20_000)
    parser.add_argument("--model-path", default="results/models/shared_double_dqn_grid4x4.pt")
    parser.add_argument("--train-log", default="results/logs/shared_double_dqn/shared_double_dqn_train_history.csv")
    return parser.parse_args()


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return end
    fraction = step / decay_steps
    return start + fraction * (end - start)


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

    q_network = QNetwork(obs_dim=obs_dim, action_dim=action_dim).to(device)
    target_network = QNetwork(obs_dim=obs_dim, action_dim=action_dim).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = torch.optim.Adam(q_network.parameters(), lr=args.lr)
    replay_buffer = ReplayBuffer(args.buffer_size)
    episode_records: list[dict] = []

    global_step = 0
    train_updates = 0

    for episode in range(args.episodes):
        env = make_grid4x4_env(num_seconds=args.num_seconds, sumo_seed=args.sumo_seed + episode)
        obs = env.reset(seed=args.sumo_seed + episode)
        episode_reward = 0.0
        episode_steps = 0

        while True:
            epsilon = linear_epsilon(
                global_step,
                args.epsilon_start,
                args.epsilon_end,
                args.epsilon_decay_steps,
            )
            actions = select_actions(
                q_network=q_network,
                obs_dict=obs,
                ts_ids=env.ts_ids,
                epsilon=epsilon,
                action_dim=action_dim,
                device=device,
            )
            next_obs, rewards, dones, _info = env.step(actions)

            for ts_id in env.ts_ids:
                replay_buffer.add(
                    Transition(
                        obs=np.asarray(obs[ts_id], dtype=np.float32),
                        action=int(actions[ts_id]),
                        reward=float(rewards[ts_id]),
                        next_obs=np.asarray(next_obs[ts_id], dtype=np.float32),
                        done=float(dones["__all__"]),
                    )
                )

            obs = next_obs
            global_step += 1
            episode_steps += 1
            episode_reward += float(np.mean(list(rewards.values())))

            if len(replay_buffer) >= args.batch_size and global_step >= args.warmup_steps:
                batch = replay_buffer.sample(args.batch_size)
                obs_batch = torch.as_tensor(np.stack([t.obs for t in batch]), dtype=torch.float32, device=device)
                action_batch = torch.as_tensor([t.action for t in batch], dtype=torch.int64, device=device).unsqueeze(1)
                reward_batch = torch.as_tensor([t.reward for t in batch], dtype=torch.float32, device=device)
                next_obs_batch = torch.as_tensor(np.stack([t.next_obs for t in batch]), dtype=torch.float32, device=device)
                done_batch = torch.as_tensor([t.done for t in batch], dtype=torch.float32, device=device)

                current_q = q_network(obs_batch).gather(1, action_batch).squeeze(1)
                with torch.no_grad():
                    next_actions = q_network(next_obs_batch).argmax(dim=1, keepdim=True)
                    next_q = target_network(next_obs_batch).gather(1, next_actions).squeeze(1)
                    target_q = reward_batch + args.gamma * (1.0 - done_batch) * next_q

                loss = nn.functional.mse_loss(current_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_updates += 1

                if train_updates % args.target_update == 0:
                    target_network.load_state_dict(q_network.state_dict())

            if dones["__all__"]:
                break

        env.close()
        mean_reward = episode_reward / max(episode_steps, 1)
        episode_records.append(
            {
                "episode": episode + 1,
                "mean_reward": mean_reward,
                "steps": episode_steps,
                "epsilon": epsilon,
                "buffer_size": len(replay_buffer),
            }
        )
        print(
            f"episode={episode + 1}/{args.episodes} "
            f"mean_reward={mean_reward:.6f} "
            f"steps={episode_steps} "
            f"epsilon={epsilon:.4f} "
            f"buffer={len(replay_buffer)}"
        )

    save_checkpoint(
        path=args.model_path,
        q_network=q_network,
        target_network=target_network,
        optimizer=optimizer,
        obs_dim=obs_dim,
        action_dim=action_dim,
    )
    save_records_to_csv(episode_records, args.train_log)
    print(f"Saved shared Double DQN model to {args.model_path}")
    print(f"Saved training log to {args.train_log}")


if __name__ == "__main__":
    main()
