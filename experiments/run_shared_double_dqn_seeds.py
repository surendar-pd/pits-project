from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run shared Double-DQN train/eval across multiple seeds.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--output-root", default="results/multiseed/shared_double_dqn")
    return parser.parse_args()


def run_command(command: list[str], cwd: Path) -> None:
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    python_bin = project_root / ".venv" / "bin" / "python"
    if not python_bin.exists():
        raise SystemExit(f"Python executable not found at {python_bin}")

    for seed in args.seeds:
        model_path = output_root / "models" / f"shared_double_dqn_seed_{seed}.pt"
        train_log = output_root / "logs" / f"seed_{seed}" / "train_history.csv"
        eval_output = output_root / "logs" / f"seed_{seed}" / "eval"

        run_command(
            [
                str(python_bin),
                "src/agents/train_shared_double_dqn.py",
                "--episodes",
                str(args.episodes),
                "--num-seconds",
                str(args.num_seconds),
                "--sumo-seed",
                str(seed),
                "--model-path",
                str(model_path),
                "--train-log",
                str(train_log),
            ],
            cwd=project_root,
        )
        run_command(
            [
                str(python_bin),
                "src/agents/evaluate_shared_double_dqn.py",
                "--model-path",
                str(model_path),
                "--episodes",
                "1",
                "--num-seconds",
                str(args.num_seconds),
                "--sumo-seed",
                str(seed),
                "--output",
                str(eval_output),
            ],
            cwd=project_root,
        )

    print(f"Completed multi-seed shared Double-DQN runs under {output_root}")


if __name__ == "__main__":
    main()
