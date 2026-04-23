from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline policies across multiple SUMO seeds.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["fixed_time", "random", "max_pressure"],
        choices=["fixed_time", "random", "max_pressure"],
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--output-root", default="results/multiseed/baselines")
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

    for policy in args.policies:
        for seed in args.seeds:
            policy_output = output_root / "logs" / policy / f"seed_{seed}"
            run_command(
                [
                    str(python_bin),
                    "experiments/run_baselines.py",
                    "--policy",
                    policy,
                    "--episodes",
                    str(args.episodes),
                    "--num-seconds",
                    str(args.num_seconds),
                    "--sumo-seed",
                    str(seed),
                    "--output",
                    str(policy_output),
                ],
                cwd=project_root,
            )

    print(f"Completed multi-seed baseline runs under {output_root}")


if __name__ == "__main__":
    main()
