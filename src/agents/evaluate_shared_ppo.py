from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.shared_actor_critic_common import load_actor_critic_network
from src.envs.make_env import make_grid4x4_env
from src.utils.logging_utils import save_records_to_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a shared-policy PPO baseline on the 4x4 SUMO task.")
    parser.add_argument("--model-path", default="results/models/shared_ppo_grid4x4.pt")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", type=int, default=42)
    parser.add_argument("--output", default="results/logs/shared_ppo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    network, _obs_dim, _action_dim = load_actor_critic_network(args.model_path, device)

    episode_summaries: list[dict] = []
    step_records: list[dict] = []

    for episode in range(args.episodes):
        env = make_grid4x4_env(num_seconds=args.num_seconds, sumo_seed=args.sumo_seed + episode)
        obs = env.reset(seed=args.sumo_seed + episode)
        reward_total = 0.0
        steps = 0

        while True:
            obs_batch = np.stack([np.asarray(obs[ts_id], dtype=np.float32) for ts_id in env.ts_ids])
            obs_tensor = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits, _values = network(obs_tensor)
            actions_tensor = torch.argmax(logits, dim=1)
            actions = {ts_id: int(actions_tensor[idx].item()) for idx, ts_id in enumerate(env.ts_ids)}

            obs, rewards, dones, info = env.step(actions)
            steps += 1
            reward_total += float(np.mean(list(rewards.values())))

            step_records.append(
                {
                    "episode": episode,
                    "step": info["step"],
                    "system_total_stopped": info["system_total_stopped"],
                    "system_total_waiting_time": float(info["system_total_waiting_time"]),
                    "system_mean_waiting_time": float(info["system_mean_waiting_time"]),
                    "system_mean_speed": float(info["system_mean_speed"]),
                    "agents_total_stopped": info["agents_total_stopped"],
                    "agents_total_accumulated_waiting_time": float(info["agents_total_accumulated_waiting_time"]),
                    "mean_reward": float(np.mean(list(rewards.values()))),
                }
            )

            if dones["__all__"]:
                break

        summary = {
            "episode": episode,
            "mean_reward": reward_total / max(steps, 1),
            "final_system_total_stopped": step_records[-1]["system_total_stopped"],
            "final_system_total_waiting_time": step_records[-1]["system_total_waiting_time"],
            "final_system_mean_waiting_time": step_records[-1]["system_mean_waiting_time"],
            "final_system_mean_speed": step_records[-1]["system_mean_speed"],
            "final_agents_total_stopped": step_records[-1]["agents_total_stopped"],
            "final_agents_total_accumulated_waiting_time": step_records[-1]["agents_total_accumulated_waiting_time"],
            "num_control_steps": steps,
        }
        episode_summaries.append(summary)
        env.close()

    save_records_to_csv(episode_summaries, output_dir / "shared_ppo_episode_summary.csv")
    save_records_to_csv(step_records, output_dir / "shared_ppo_step_metrics.csv")

    print(f"Saved episode summary to {output_dir / 'shared_ppo_episode_summary.csv'}")
    print(f"Saved step metrics to {output_dir / 'shared_ppo_step_metrics.csv'}")
    print("Last episode summary:")
    print(episode_summaries[-1])


if __name__ == "__main__":
    main()
