from __future__ import annotations

import random
from dataclasses import dataclass, field

from sumo_rl import SumoEnvironment


class MultiAgentPolicy:
    name: str

    def reset(self, env: SumoEnvironment) -> None:
        """Reset any policy state before a new episode."""

    def act(self, env: SumoEnvironment, observations: dict) -> dict[str, int]:
        raise NotImplementedError


@dataclass
class RandomPolicy(MultiAgentPolicy):
    seed: int = 42
    name: str = "random"
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def act(self, env: SumoEnvironment, observations: dict) -> dict[str, int]:
        return {
            ts_id: self.rng.randrange(env.action_spaces(ts_id).n)
            for ts_id in env.ts_ids
        }


@dataclass
class FixedTimePolicy(MultiAgentPolicy):
    name: str = "fixed_time"
    offsets: dict[str, int] = field(default_factory=dict)

    def reset(self, env: SumoEnvironment) -> None:
        self.offsets = {ts_id: index for index, ts_id in enumerate(env.ts_ids)}

    def act(self, env: SumoEnvironment, observations: dict) -> dict[str, int]:
        actions: dict[str, int] = {}
        for ts_id in env.ts_ids:
            ts = env.traffic_signals[ts_id]
            phase = (self.offsets[ts_id] + (env.sim_step // env.delta_time)) % ts.num_green_phases
            actions[ts_id] = int(phase)
        return actions


@dataclass
class MaxPressurePolicy(MultiAgentPolicy):
    name: str = "max_pressure"

    def act(self, env: SumoEnvironment, observations: dict) -> dict[str, int]:
        return {
            ts_id: self._best_phase(env, ts_id)
            for ts_id in env.ts_ids
        }

    def _best_phase(self, env: SumoEnvironment, ts_id: str) -> int:
        ts = env.traffic_signals[ts_id]
        controlled_links = env.sumo.trafficlight.getControlledLinks(ts_id)
        best_phase = 0
        best_pressure = float("-inf")

        for phase_idx, phase in enumerate(ts.green_phases):
            pressure = 0.0
            for signal_idx, link_group in enumerate(controlled_links):
                if signal_idx >= len(phase.state):
                    continue
                if phase.state[signal_idx] not in ("G", "g"):
                    continue
                for incoming_lane, outgoing_lane, _ in link_group:
                    incoming = env.sumo.lane.getLastStepHaltingNumber(incoming_lane)
                    outgoing = env.sumo.lane.getLastStepHaltingNumber(outgoing_lane)
                    pressure += incoming - outgoing

            if pressure > best_pressure:
                best_pressure = pressure
                best_phase = phase_idx

        return best_phase
