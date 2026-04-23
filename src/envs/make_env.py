from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import sumo_rl
from sumo_rl import SumoEnvironment


@dataclass(frozen=True)
class SumoScenario:
    name: str
    net_file: str
    route_file: str


def get_sumo_rl_root() -> Path:
    return Path(os.path.dirname(sumo_rl.__file__))


def get_grid4x4_scenario(route_variant: str = "grid4x4_1.rou.xml") -> SumoScenario:
    root = get_sumo_rl_root() / "nets" / "RESCO" / "grid4x4"
    return SumoScenario(
        name="resco-grid4x4",
        net_file=str(root / "grid4x4.net.xml"),
        route_file=str(root / route_variant),
    )


def make_grid4x4_env(
    *,
    use_gui: bool = False,
    num_seconds: int = 3600,
    delta_time: int = 5,
    yellow_time: int = 3,
    min_green: int = 5,
    max_green: int = 60,
    reward_fn: str = "diff-waiting-time",
    out_csv_name: str | None = None,
    sumo_seed: int | str = 42,
    fixed_ts: bool = False,
) -> SumoEnvironment:
    scenario = get_grid4x4_scenario()
    return SumoEnvironment(
        net_file=scenario.net_file,
        route_file=scenario.route_file,
        use_gui=use_gui,
        num_seconds=num_seconds,
        delta_time=delta_time,
        yellow_time=yellow_time,
        min_green=min_green,
        max_green=max_green,
        reward_fn=reward_fn,
        out_csv_name=out_csv_name,
        single_agent=False,
        sumo_seed=sumo_seed,
        fixed_ts=fixed_ts,
    )
