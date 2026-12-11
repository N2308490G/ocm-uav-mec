"""Four paper metrics with explicit aggregation identities."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import SlotOutcome


@dataclass
class MetricAccumulator:
    slot_total_cost: list[float] = field(default_factory=list)
    slot_mean_delay: list[float] = field(default_factory=list)
    slot_ud_energy: list[float] = field(default_factory=list)
    slot_suav_mean_energy: list[float] = field(default_factory=list)

    def add(self, outcome: SlotOutcome, gamma_time: float = 0.7,
            gamma_energy: float = 0.3) -> None:
        cost = float(np.sum(gamma_time * outcome.task_delay_s + gamma_energy * outcome.ud_energy_j))
        self.slot_total_cost.append(cost)
        self.slot_mean_delay.append(float(np.mean(outcome.task_delay_s)))
        self.slot_ud_energy.append(float(np.sum(outcome.ud_energy_j)))
        self.slot_suav_mean_energy.append(float(np.mean(
            outcome.suav_compute_energy_j + outcome.suav_propulsion_energy_j
        )))

    def summary(self) -> dict[str, float]:
        if not self.slot_total_cost:
            raise ValueError("at least one slot is required")
        return {
            "ud_total_cost": float(np.mean(self.slot_total_cost)),
            "mean_task_delay_s": float(np.mean(self.slot_mean_delay)),
            "ud_cumulative_energy_j": float(np.sum(self.slot_ud_energy)),
            "suav_mean_energy_j": float(np.mean(self.slot_suav_mean_energy)),
        }


def reconstruct_four_metrics(outcomes: list[SlotOutcome], gamma_time: float = 0.7,
                             gamma_energy: float = 0.3) -> dict[str, float]:
    accumulator = MetricAccumulator()
    for outcome in outcomes:
        accumulator.add(outcome, gamma_time, gamma_energy)
    return accumulator.summary()

