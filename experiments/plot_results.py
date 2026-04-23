from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plots import save_bar_plot, save_error_bar_plot, save_line_plot, save_line_plot_with_band


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate report-ready plots from baseline and shared-DQN outputs.")
    parser.add_argument("--comparison-csv", default="results/logs/comparison/final_comparison.csv")
    parser.add_argument("--shared-dqn-step-csv", default="results/logs/shared_dqn/shared_dqn_step_metrics.csv")
    parser.add_argument("--shared-dqn-train-log", default="results/logs/shared_dqn/shared_dqn_train_history.csv")
    parser.add_argument("--fair-comparison-csv", default="results/multiseed/comparison/fair_comparison_summary.csv")
    parser.add_argument("--baseline-multiseed-root", default="results/multiseed/baselines/logs")
    parser.add_argument("--shared-dqn-multiseed-root", default="results/multiseed/shared_dqn/logs")
    parser.add_argument("--output-dir", default="results/plots")
    return parser.parse_args()


def collect_method_timeseries(
    *,
    method: str,
    pattern: str,
    metric: str,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for csv_path in sorted(Path().glob(pattern)):
        frame = pd.read_csv(csv_path)
        if metric not in frame.columns or "step" not in frame.columns:
            continue
        seed_part = next((part for part in csv_path.parts if part.startswith("seed_")), "")
        seed = int(seed_part.split("_")[-1]) if seed_part else 0
        rows.append(
            pd.DataFrame(
                {
                    "method": method,
                    "seed": seed,
                    "step": frame["step"],
                    metric: frame[metric],
                }
            )
        )

    if not rows:
        return pd.DataFrame(columns=["method", "seed", "step", metric])

    return pd.concat(rows, ignore_index=True)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.read_csv(args.comparison_csv)
    save_bar_plot(
        frame=comparison,
        x="method",
        y="final_system_mean_waiting_time",
        title="Final Mean Waiting Time by Method",
        ylabel="Mean Waiting Time (s)",
        output_path=output_dir / "comparison_mean_waiting_time.png",
    )
    save_bar_plot(
        frame=comparison,
        x="method",
        y="final_system_total_waiting_time",
        title="Final Total Waiting Time by Method",
        ylabel="Total Waiting Time (s)",
        output_path=output_dir / "comparison_total_waiting_time.png",
    )
    save_bar_plot(
        frame=comparison,
        x="method",
        y="final_system_total_stopped",
        title="Final Stopped Vehicles by Method",
        ylabel="Stopped Vehicles",
        output_path=output_dir / "comparison_total_stopped.png",
    )

    fair_comparison_path = Path(args.fair_comparison_csv)
    if fair_comparison_path.exists():
        fair_comparison = pd.read_csv(fair_comparison_path)
        save_error_bar_plot(
            frame=fair_comparison,
            x="method",
            y="final_system_mean_waiting_time_mean",
            yerr="final_system_mean_waiting_time_std",
            title="Seed-Averaged Mean Waiting Time by Method",
            ylabel="Mean Waiting Time (s)",
            output_path=output_dir / "fair_comparison_mean_waiting_time.png",
        )
        save_error_bar_plot(
            frame=fair_comparison,
            x="method",
            y="final_system_total_waiting_time_mean",
            yerr="final_system_total_waiting_time_std",
            title="Seed-Averaged Total Waiting Time by Method",
            ylabel="Total Waiting Time (s)",
            output_path=output_dir / "fair_comparison_total_waiting_time.png",
        )
        save_error_bar_plot(
            frame=fair_comparison,
            x="method",
            y="final_system_total_stopped_mean",
            yerr="final_system_total_stopped_std",
            title="Seed-Averaged Stopped Vehicles by Method",
            ylabel="Stopped Vehicles",
            output_path=output_dir / "fair_comparison_total_stopped.png",
        )

    train_log_path = Path(args.shared_dqn_train_log)
    if train_log_path.exists():
        dqn_train = pd.read_csv(train_log_path)
        save_line_plot(
            frame=dqn_train,
            x="episode",
            y="mean_reward",
            title="Shared DQN Mean Reward by Episode",
            ylabel="Mean Reward",
            output_path=output_dir / "shared_dqn_mean_reward_curve.png",
        )
    else:
        dqn_steps = pd.read_csv(args.shared_dqn_step_csv)
        save_line_plot(
            frame=dqn_steps,
            x="step",
            y="mean_reward",
            title="Shared DQN Mean Reward Over Time",
            ylabel="Mean Reward",
            output_path=output_dir / "shared_dqn_mean_reward_curve.png",
        )

    baseline_root = Path(args.baseline_multiseed_root)
    shared_dqn_root = Path(args.shared_dqn_multiseed_root)
    dqn_series = collect_method_timeseries(
        method="Shared DQN",
        pattern=str(shared_dqn_root / "seed_*" / "eval" / "shared_dqn_step_metrics.csv"),
        metric="system_mean_waiting_time",
    )
    max_pressure_series = collect_method_timeseries(
        method="MaxPressure",
        pattern=str(baseline_root / "max_pressure" / "seed_*" / "max_pressure_step_metrics.csv"),
        metric="system_mean_waiting_time",
    )
    combined_series = pd.concat([dqn_series, max_pressure_series], ignore_index=True)
    if not combined_series.empty:
        summary = (
            combined_series.groupby(["method", "step"])["system_mean_waiting_time"]
            .agg(["mean", "std"])
            .reset_index()
            .fillna(0.0)
        )
        summary.columns = ["method", "step", "mean_waiting_time", "std_waiting_time"]
        save_line_plot_with_band(
            frame=summary,
            x="step",
            y="mean_waiting_time",
            yerr="std_waiting_time",
            series="method",
            title="Shared DQN vs MaxPressure Mean Waiting Time Over Time",
            ylabel="Mean Waiting Time (s)",
            output_path=output_dir / "dqn_vs_maxpressure_waiting_time_over_time.png",
        )

    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
