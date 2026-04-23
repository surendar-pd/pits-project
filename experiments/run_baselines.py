from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.policies import FixedTimePolicy, MaxPressurePolicy, MultiAgentPolicy, RandomPolicy
from src.envs.make_env import make_grid4x4_env
from src.utils.logging_utils import save_records_to_csv


POLICIES: dict[str, type[MultiAgentPolicy]] = {
    "random": RandomPolicy,
    "fixed_time": FixedTimePolicy,
    "max_pressure": MaxPressurePolicy,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline traffic-signal control policies on the RESCO 4x4 grid.")
    parser.add_argument("--policy", choices=sorted(POLICIES.keys()), required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", default=42)
    parser.add_argument("--output", default="results/logs/baselines")
    return parser.parse_args()


def run_episode(policy: MultiAgentPolicy, episode_index: int, num_seconds: int, sumo_seed: int | str) -> tuple[dict, list[dict]]:
    env = make_grid4x4_env(
        num_seconds=num_seconds,
        sumo_seed=sumo_seed,
        out_csv_name=None,
    )
    observations = env.reset(seed=int(sumo_seed) if isinstance(sumo_seed, int) or str(sumo_seed).isdigit() else None)
    policy.reset(env)

    step_records: list[dict] = []
    reward_total = 0.0
    steps = 0

    while True:
        actions = policy.act(env, observations)
        observations, rewards, dones, info = env.step(actions)
        steps += 1
        reward_total += sum(rewards.values()) / len(rewards)
        step_records.append(
            {
                "episode": episode_index,
                "step": info["step"],
                "system_total_stopped": info["system_total_stopped"],
                "system_total_waiting_time": float(info["system_total_waiting_time"]),
                "system_mean_waiting_time": float(info["system_mean_waiting_time"]),
                "system_mean_speed": float(info["system_mean_speed"]),
                "agents_total_stopped": info["agents_total_stopped"],
                "agents_total_accumulated_waiting_time": float(info["agents_total_accumulated_waiting_time"]),
                "mean_reward": sum(rewards.values()) / len(rewards),
            }
        )
        if dones["__all__"]:
            break

    env.close()

    summary = {
        "episode": episode_index,
        "mean_reward": reward_total / max(steps, 1),
        "final_system_total_stopped": step_records[-1]["system_total_stopped"],
        "final_system_total_waiting_time": step_records[-1]["system_total_waiting_time"],
        "final_system_mean_waiting_time": step_records[-1]["system_mean_waiting_time"],
        "final_system_mean_speed": step_records[-1]["system_mean_speed"],
        "final_agents_total_stopped": step_records[-1]["agents_total_stopped"],
        "final_agents_total_accumulated_waiting_time": step_records[-1]["agents_total_accumulated_waiting_time"],
        "num_control_steps": steps,
    }
    return summary, step_records


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    policy = POLICIES[args.policy]()
    episode_summaries: list[dict] = []
    step_records: list[dict] = []

    for episode in range(args.episodes):
        summary, records = run_episode(
            policy=policy,
            episode_index=episode,
            num_seconds=args.num_seconds,
            sumo_seed=args.sumo_seed,
        )
        episode_summaries.append(summary)
        step_records.extend(records)

    save_records_to_csv(
        episode_summaries,
        output_dir / f"{args.policy}_episode_summary.csv",
    )
    save_records_to_csv(
        step_records,
        output_dir / f"{args.policy}_step_metrics.csv",
    )

    print(f"Saved episode summary to {output_dir / f'{args.policy}_episode_summary.csv'}")
    print(f"Saved step metrics to {output_dir / f'{args.policy}_step_metrics.csv'}")
    print("Last episode summary:")
    print(episode_summaries[-1])


if __name__ == "__main__":
    main()
