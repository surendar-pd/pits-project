from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.envs.centralized_env import CentralizedGrid4x4Env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train centralized PPO on the 4x4 SUMO traffic signal control task.")
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--num-seconds", type=int, default=600)
    parser.add_argument("--sumo-seed", type=int, default=42)
    parser.add_argument("--model-path", default="results/models/ppo_grid4x4.zip")
    parser.add_argument("--tensorboard-log", default=None)
    return parser.parse_args()


def make_env(num_seconds: int, sumo_seed: int) -> Monitor:
    env = CentralizedGrid4x4Env(
        use_gui=False,
        num_seconds=num_seconds,
        sumo_seed=sumo_seed,
    )
    return Monitor(env)


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if args.tensorboard_log:
        Path(args.tensorboard_log).mkdir(parents=True, exist_ok=True)

    env = make_env(args.num_seconds, args.sumo_seed)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=args.tensorboard_log,
        n_steps=256,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        clip_range=0.2,
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    model.save(model_path)
    env.close()

    print(f"Saved PPO model to {model_path}")


if __name__ == "__main__":
    main()
