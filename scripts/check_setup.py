from __future__ import annotations

import os
import shutil


def main() -> None:
    sumo_home = os.environ.get("SUMO_HOME")
    print(f"SUMO_HOME={sumo_home}")
    print(f"sumo_binary={shutil.which('sumo')}")

    if not sumo_home:
        raise SystemExit("SUMO_HOME is not set. Run: source scripts/activate_sumo_env.sh")

    import gymnasium  # noqa: F401
    import stable_baselines3  # noqa: F401
    import sumo_rl  # noqa: F401
    import sumolib  # noqa: F401
    import traci  # noqa: F401

    print("Core imports succeeded.")


if __name__ == "__main__":
    main()
