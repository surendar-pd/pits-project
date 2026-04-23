from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging_utils import save_records_to_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate baseline and shared-DQN evaluation results into one comparison table.")
    parser.add_argument("--baselines-dir", default="results/logs/baselines")
    parser.add_argument("--shared-dqn-dir", default="results/logs/shared_dqn")
    parser.add_argument("--output", default="results/logs/comparison/final_comparison.csv")
    return parser.parse_args()


def load_summary(path: Path, method_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["method"] = method_name
    return frame


def main() -> None:
    args = parse_args()
    baselines_dir = Path(args.baselines_dir)
    shared_dqn_dir = Path(args.shared_dqn_dir)

    frames = [
        load_summary(baselines_dir / "fixed_time_episode_summary.csv", "Fixed-Time"),
        load_summary(baselines_dir / "random_episode_summary.csv", "Random"),
        load_summary(baselines_dir / "max_pressure_episode_summary.csv", "MaxPressure"),
        load_summary(shared_dqn_dir / "shared_dqn_episode_summary.csv", "Shared DQN"),
    ]
    combined = pd.concat(frames, ignore_index=True)
    ordered_columns = [
        "method",
        "episode",
        "mean_reward",
        "final_system_total_stopped",
        "final_system_total_waiting_time",
        "final_system_mean_waiting_time",
        "final_system_mean_speed",
        "final_agents_total_stopped",
        "final_agents_total_accumulated_waiting_time",
        "num_control_steps",
    ]
    combined = combined[ordered_columns]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    print(f"Saved combined comparison table to {output_path}")
    print(combined)


if __name__ == "__main__":
    main()
