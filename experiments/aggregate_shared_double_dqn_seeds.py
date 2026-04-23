from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed shared Double-DQN evaluation results.")
    parser.add_argument("--input-root", default="results/multiseed/shared_double_dqn/logs")
    parser.add_argument("--output", default="results/multiseed/shared_double_dqn/shared_double_dqn_seed_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    rows: list[pd.DataFrame] = []

    for seed_dir in sorted(input_root.glob("seed_*")):
        seed = int(seed_dir.name.split("_")[-1])
        eval_csv = seed_dir / "eval" / "shared_double_dqn_episode_summary.csv"
        if not eval_csv.exists():
            continue
        frame = pd.read_csv(eval_csv)
        frame["seed"] = seed
        rows.append(frame)

    if not rows:
        raise SystemExit(f"No evaluation CSVs found under {input_root}")

    combined = pd.concat(rows, ignore_index=True)
    metric_columns = [
        "mean_reward",
        "final_system_total_stopped",
        "final_system_total_waiting_time",
        "final_system_mean_waiting_time",
        "final_system_mean_speed",
        "final_agents_total_stopped",
        "final_agents_total_accumulated_waiting_time",
        "num_control_steps",
    ]
    summary = combined[metric_columns].agg(["mean", "std"]).T.reset_index()
    summary.columns = ["metric", "mean", "std"]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path.parent / "shared_double_dqn_seed_runs.csv", index=False)
    summary.to_csv(output_path, index=False)

    print(f"Saved per-seed runs to {output_path.parent / 'shared_double_dqn_seed_runs.csv'}")
    print(f"Saved summary to {output_path}")
    print(summary)


if __name__ == "__main__":
    main()
