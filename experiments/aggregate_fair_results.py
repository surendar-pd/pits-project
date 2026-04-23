from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BASELINE_METHOD_ORDER = ["Fixed-Time", "Random", "MaxPressure"]

METRICS = [
    "mean_reward",
    "final_system_total_stopped",
    "final_system_total_waiting_time",
    "final_system_mean_waiting_time",
    "final_system_mean_speed",
    "final_agents_total_stopped",
    "final_agents_total_accumulated_waiting_time",
    "num_control_steps",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a fair seed-averaged comparison table across all methods.")
    parser.add_argument("--baseline-summary", default="results/multiseed/baselines/baseline_seed_summary.csv")
    parser.add_argument("--shared-dqn-runs", default="results/multiseed/shared_dqn/shared_dqn_seed_runs.csv")
    parser.add_argument("--shared-double-dqn-runs", default="results/multiseed/shared_double_dqn/shared_double_dqn_seed_runs.csv")
    parser.add_argument("--shared-ppo-runs", default="results/multiseed/shared_ppo/shared_ppo_seed_runs.csv")
    parser.add_argument("--output-root", default="results/multiseed/comparison")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_summary = pd.read_csv(args.baseline_summary)
    shared_dqn_runs = pd.read_csv(args.shared_dqn_runs)
    shared_double_dqn_path = Path(args.shared_double_dqn_runs)
    shared_ppo_path = Path(args.shared_ppo_runs)

    shared_dqn_summary = shared_dqn_runs[METRICS].agg(["mean", "std"]).T.reset_index()
    shared_dqn_summary.columns = ["metric", "mean", "std"]
    shared_dqn_row = {"method": "Shared DQN"}
    for _, row in shared_dqn_summary.iterrows():
        shared_dqn_row[f"{row['metric']}_mean"] = row["mean"]
        shared_dqn_row[f"{row['metric']}_std"] = row["std"]

    extra_rows: list[dict] = [shared_dqn_row]
    if shared_double_dqn_path.exists():
        shared_double_dqn_runs = pd.read_csv(shared_double_dqn_path)
        shared_double_dqn_summary = shared_double_dqn_runs[METRICS].agg(["mean", "std"]).T.reset_index()
        shared_double_dqn_summary.columns = ["metric", "mean", "std"]
        shared_double_dqn_row = {"method": "Shared Double DQN"}
        for _, row in shared_double_dqn_summary.iterrows():
            shared_double_dqn_row[f"{row['metric']}_mean"] = row["mean"]
            shared_double_dqn_row[f"{row['metric']}_std"] = row["std"]
        extra_rows.append(shared_double_dqn_row)

    if shared_ppo_path.exists():
        shared_ppo_runs = pd.read_csv(shared_ppo_path)
        shared_ppo_summary = shared_ppo_runs[METRICS].agg(["mean", "std"]).T.reset_index()
        shared_ppo_summary.columns = ["metric", "mean", "std"]
        shared_ppo_row = {"method": "Shared PPO"}
        for _, row in shared_ppo_summary.iterrows():
            shared_ppo_row[f"{row['metric']}_mean"] = row["mean"]
            shared_ppo_row[f"{row['metric']}_std"] = row["std"]
        extra_rows.append(shared_ppo_row)

    baseline_rows = baseline_summary.drop(columns=["policy"]).to_dict(orient="records")
    comparison = pd.DataFrame([*baseline_rows, *extra_rows])
    method_order = [*BASELINE_METHOD_ORDER, "Shared DQN", "Shared Double DQN", "Shared PPO"]
    comparison["method"] = pd.Categorical(comparison["method"], categories=method_order, ordered=True)
    comparison = comparison.sort_values("method").reset_index(drop=True).fillna(0.0)

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "fair_comparison_summary.csv"
    comparison.to_csv(output_path, index=False)

    display_cols = [
        "method",
        "final_system_mean_waiting_time_mean",
        "final_system_mean_waiting_time_std",
        "final_system_total_waiting_time_mean",
        "final_system_total_waiting_time_std",
        "final_system_total_stopped_mean",
        "final_system_total_stopped_std",
    ]
    print(f"Saved fair comparison summary to {output_path}")
    print(comparison[display_cols])


if __name__ == "__main__":
    main()
