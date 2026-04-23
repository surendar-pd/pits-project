from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METHOD_NAMES = {
    "fixed_time": "Fixed-Time",
    "random": "Random",
    "max_pressure": "MaxPressure",
}

METRIC_COLUMNS = [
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
    parser = argparse.ArgumentParser(description="Aggregate multi-seed baseline evaluation results.")
    parser.add_argument("--input-root", default="results/multiseed/baselines/logs")
    parser.add_argument("--output-root", default="results/multiseed/baselines")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    rows: list[pd.DataFrame] = []

    for policy_dir in sorted(input_root.iterdir()):
        if not policy_dir.is_dir() or policy_dir.name not in METHOD_NAMES:
            continue
        for seed_dir in sorted(policy_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_")[-1])
            eval_csv = seed_dir / f"{policy_dir.name}_episode_summary.csv"
            if not eval_csv.exists():
                continue
            frame = pd.read_csv(eval_csv)
            frame["seed"] = seed
            frame["policy"] = policy_dir.name
            frame["method"] = METHOD_NAMES[policy_dir.name]
            rows.append(frame)

    if not rows:
        raise SystemExit(f"No baseline seed CSVs found under {input_root}")

    combined = pd.concat(rows, ignore_index=True)
    summary = combined.groupby(["policy", "method"])[METRIC_COLUMNS].agg(["mean", "std"]).reset_index()
    summary.columns = [
        column if isinstance(column, str) else "_".join(part for part in column if part)
        for column in summary.columns.to_flat_index()
    ]
    summary = summary.fillna(0.0)

    output_root.mkdir(parents=True, exist_ok=True)
    runs_path = output_root / "baseline_seed_runs.csv"
    summary_path = output_root / "baseline_seed_summary.csv"
    combined.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Saved per-seed baseline runs to {runs_path}")
    print(f"Saved baseline summary to {summary_path}")
    print(summary[["method", "final_system_mean_waiting_time_mean", "final_system_mean_waiting_time_std"]])


if __name__ == "__main__":
    main()
