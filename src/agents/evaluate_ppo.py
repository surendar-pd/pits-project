from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO

from src.envs.centralized_env import CentralizedGrid4x4Env
from src.utils.logging_utils import save_records_to_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO controller on the 4x4 SUMO task.")
    parser.add_argument("--model-path", default="results/models/ppo_grid4x4.zip")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", type=int, default=42)
    parser.add_argument("--output", default="results/logs/ppo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(model_path)
    episode_summaries: list[dict] = []
    step_records: list[dict] = []

    for episode in range(args.episodes):
        env = CentralizedGrid4x4Env(
            use_gui=False,
            num_seconds=args.num_seconds,
            sumo_seed=args.sumo_seed + episode,
        )
        obs, _ = env.reset(seed=args.sumo_seed + episode)
        reward_total = 0.0
        steps = 0

        while True:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            reward_total += float(reward)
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
                    "mean_reward": float(reward),
                }
            )
            if terminated or truncated:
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

    save_records_to_csv(episode_summaries, output_dir / "ppo_episode_summary.csv")
    save_records_to_csv(step_records, output_dir / "ppo_step_metrics.csv")

    print(f"Saved episode summary to {output_dir / 'ppo_episode_summary.csv'}")
    print(f"Saved step metrics to {output_dir / 'ppo_step_metrics.csv'}")
    print("Last episode summary:")
    print(episode_summaries[-1])


if __name__ == "__main__":
    main()
