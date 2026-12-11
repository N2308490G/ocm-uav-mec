"""Typed state and decision containers for the clean-room solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _array(value, *, ndim: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite {ndim}-D array")
    return result


@dataclass(frozen=True)
class TaskBatch:
    data_bits: np.ndarray
    cycles_per_bit: np.ndarray
    deadline_s: np.ndarray
    user_cpu_hz: np.ndarray
    user_xy: np.ndarray
    gamma_time: np.ndarray
    gamma_energy: np.ndarray
    tx_power_w: np.ndarray

    def __post_init__(self) -> None:
        data = _array(self.data_bits, ndim=1, name="data_bits")
        n = len(data)
        arrays = {
            "cycles_per_bit": _array(self.cycles_per_bit, ndim=1, name="cycles_per_bit"),
            "deadline_s": _array(self.deadline_s, ndim=1, name="deadline_s"),
            "user_cpu_hz": _array(self.user_cpu_hz, ndim=1, name="user_cpu_hz"),
            "gamma_time": _array(self.gamma_time, ndim=1, name="gamma_time"),
            "gamma_energy": _array(self.gamma_energy, ndim=1, name="gamma_energy"),
            "tx_power_w": _array(self.tx_power_w, ndim=1, name="tx_power_w"),
        }
        user_xy = _array(self.user_xy, ndim=2, name="user_xy")
        if user_xy.shape != (n, 2) or any(len(value) != n for value in arrays.values()):
            raise ValueError("TaskBatch shapes are inconsistent")
        if np.any(data <= 0) or any(np.any(value <= 0) for value in arrays.values() if value is not arrays["gamma_energy"]):
            raise ValueError("task, CPU, deadline, and time-weight values must be positive")
        if np.any(arrays["gamma_energy"] < 0):
            raise ValueError("energy weights must be non-negative")
        if not np.allclose(arrays["gamma_time"] + arrays["gamma_energy"], 1.0, atol=1e-12):
            raise ValueError("per-user QoE weights must sum to one")
        for key, value in arrays.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "data_bits", data)
        object.__setattr__(self, "user_xy", user_xy)

    @property
    def users(self) -> int:
        return len(self.data_bits)

    @property
    def cycles(self) -> np.ndarray:
        return self.data_bits * self.cycles_per_bit


@dataclass(frozen=True)
class VirtualQueues:
    compute_j: np.ndarray
    propulsion_j: np.ndarray

    def __post_init__(self) -> None:
        compute = _array(self.compute_j, ndim=1, name="compute queue")
        propulsion = _array(self.propulsion_j, ndim=1, name="propulsion queue")
        if compute.shape != propulsion.shape or np.any(compute < 0) or np.any(propulsion < 0):
            raise ValueError("virtual queues must be non-negative and shape-aligned")
        object.__setattr__(self, "compute_j", compute)
        object.__setattr__(self, "propulsion_j", propulsion)


@dataclass(frozen=True)
class NetworkState:
    luav_xy: np.ndarray
    suav_xy: np.ndarray
    queues: VirtualQueues
    slot: int = 0

    def __post_init__(self) -> None:
        luav = _array(self.luav_xy, ndim=1, name="luav_xy")
        suav = _array(self.suav_xy, ndim=2, name="suav_xy")
        if luav.shape != (2,) or suav.shape[1:] != (2,) or len(suav) != len(self.queues.compute_j):
            raise ValueError("NetworkState shapes are inconsistent")
        if self.slot < 0:
            raise ValueError("slot must be non-negative")
        object.__setattr__(self, "luav_xy", luav)
        object.__setattr__(self, "suav_xy", suav)


@dataclass(frozen=True)
class ChannelSnapshot:
    full_band_rates_bps: np.ndarray
    los_probability: np.ndarray
    fading_power_los: np.ndarray
    fading_power_nlos: np.ndarray
    phi_suav_m2: np.ndarray

    def __post_init__(self) -> None:
        rates = _array(self.full_band_rates_bps, ndim=2, name="full_band_rates_bps")
        rho = _array(self.los_probability, ndim=2, name="los_probability")
        h_los = _array(self.fading_power_los, ndim=2, name="fading_power_los")
        h_nlos = _array(self.fading_power_nlos, ndim=2, name="fading_power_nlos")
        phi = _array(self.phi_suav_m2, ndim=2, name="phi_suav_m2")
        if rates.shape != rho.shape or rates.shape != h_los.shape or rates.shape != h_nlos.shape:
            raise ValueError("ChannelSnapshot server-user shapes disagree")
        if phi.shape != (rates.shape[0] - 1, rates.shape[1]):
            raise ValueError("phi_suav_m2 must exclude the LUAV row")
        if np.any(rates <= 0) or np.any(phi <= 0) or np.any((rho < 0) | (rho > 1)):
            raise ValueError("invalid channel values")
        object.__setattr__(self, "full_band_rates_bps", rates)
        object.__setattr__(self, "los_probability", rho)
        object.__setattr__(self, "fading_power_los", h_los)
        object.__setattr__(self, "fading_power_nlos", h_nlos)
        object.__setattr__(self, "phi_suav_m2", phi)


@dataclass(frozen=True)
class ResourceAllocation:
    assignment: np.ndarray
    cpu_share: np.ndarray
    bandwidth_share: np.ndarray
    task_delay_s: np.ndarray
    ud_energy_j: np.ndarray
    feasible: bool
    kkt_cpu_residual: float
    kkt_bandwidth_residual: float


@dataclass(frozen=True)
class Stage1Decision:
    resources: ResourceAllocation
    converged: bool
    sweeps: int
    potential_trace: tuple[float, ...]
    accepted_moves: int


@dataclass(frozen=True)
class Stage2Decision:
    next_suav_xy: np.ndarray
    success: bool
    iterations: int
    objective_trace: tuple[float, ...]
    maximum_speed_mps: float
    minimum_separation_m: float
    message: str


@dataclass(frozen=True)
class SlotOutcome:
    slot: int
    chronology: tuple[str, ...]
    assignment: np.ndarray
    cpu_share: np.ndarray
    bandwidth_share: np.ndarray
    task_delay_s: np.ndarray
    ud_energy_j: np.ndarray
    suav_compute_energy_j: np.ndarray
    suav_propulsion_energy_j: np.ndarray
    next_state: NetworkState
    stage1: Stage1Decision
    stage2: Stage2Decision
    controller_wall_s: float

    @property
    def ud_total_cost(self) -> float:
        return float(np.sum(self.task_delay_s * 0.7 + self.ud_energy_j * 0.3))

