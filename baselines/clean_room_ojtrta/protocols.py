"""Frozen symmetric task-size and horizon protocols."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CyclesPerBitConfig, FINAL_SEED_FIRST, FINAL_SEED_LAST


@dataclass(frozen=True)
class EvaluationProtocol:
    name: str
    task_mode: str
    horizon: int
    data_min_mbit: float
    data_axis_mbit: float

    def sample_data_bits(self, rng: np.random.Generator, users: int) -> np.ndarray:
        if self.task_mode == "uniform_upper":
            return rng.uniform(self.data_min_mbit, self.data_axis_mbit, users) * 1e6
        if self.task_mode == "fixed":
            return np.full(users, self.data_axis_mbit * 1e6, dtype=np.float64)
        raise ValueError("unknown task mode")


def protocol_a(data_axis_mbit: float = 1.0) -> EvaluationProtocol:
    return EvaluationProtocol(
        name="Protocol-A-source-facing-upper",
        task_mode="uniform_upper",
        horizon=100,
        data_min_mbit=0.2,
        data_axis_mbit=float(data_axis_mbit),
    )


def protocol_b(data_axis_mbit: float = 1.0) -> EvaluationProtocol:
    return EvaluationProtocol(
        name="Protocol-B-fixed-80-sensitivity",
        task_mode="fixed",
        horizon=80,
        data_min_mbit=float(data_axis_mbit),
        data_axis_mbit=float(data_axis_mbit),
    )


def sample_cycles_per_bit(rng: np.random.Generator, users: int,
                          config: CyclesPerBitConfig) -> np.ndarray:
    if config.distribution == "uniform":
        return rng.uniform(config.minimum, config.maximum, users)
    if config.distribution == "fixed":
        if abs(config.maximum - config.minimum) > 1e-12:
            raise ValueError("fixed cycles distribution needs equal bounds")
        return np.full(users, config.minimum, dtype=np.float64)
    if config.distribution == "discrete_uniform":
        low = int(round(config.minimum))
        high = int(round(config.maximum))
        return rng.integers(low, high + 1, users).astype(np.float64)
    raise ValueError("unsupported cycles-per-bit distribution")


def assert_development_seed(seed: int) -> None:
    if FINAL_SEED_FIRST <= int(seed) <= FINAL_SEED_LAST:
        raise ValueError("final holdout seed is forbidden before complete freeze")


def scenario_grid() -> list[dict[str, float | int | str]]:
    """The 15 predeclared axes that produce four metrics each."""
    scenarios: list[dict[str, float | int | str]] = []
    for users in (20, 40, 60, 80, 100):
        scenarios.append({"axis": "users", "value": users, "users": users,
                          "data_axis_mbit": 1.0, "suav_cpu_ghz": 20.0})
    for data in (0.2, 0.4, 0.6, 0.8, 1.0):
        scenarios.append({"axis": "data_axis_mbit", "value": data, "users": 60,
                          "data_axis_mbit": data, "suav_cpu_ghz": 20.0})
    for cpu in (10.0, 15.0, 20.0, 25.0, 30.0):
        scenarios.append({"axis": "suav_cpu_ghz", "value": cpu, "users": 60,
                          "data_axis_mbit": 1.0, "suav_cpu_ghz": cpu})
    return scenarios

