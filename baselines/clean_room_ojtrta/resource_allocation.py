"""Closed-form KKT resource allocation for a fixed offloading profile."""

from __future__ import annotations

import numpy as np

from .equations import local_delay_s, local_energy_j, remote_delay_s, remote_ud_energy_j
from .models import ResourceAllocation, TaskBatch


def _relative_range(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    scale = max(float(np.max(np.abs(values))), 1e-30)
    return float((np.max(values) - np.min(values)) / scale)


def allocate_resources(task: TaskBatch, assignment: np.ndarray,
                       server_cpu_hz: np.ndarray, full_band_rates_bps: np.ndarray,
                       local_kappa: float, *, enforce_all_remote_deadlines: bool = True) -> ResourceAllocation:
    """Apply the square-root KKT solution in author-v2 Eq. ``eq.solution``.

    Assignment encoding is 0=local and 1..S=remote servers.  CPU and bandwidth
    shares are normalized independently for each remote server.
    """
    assignment = np.asarray(assignment, dtype=np.int64)
    server_cpu_hz = np.asarray(server_cpu_hz, dtype=np.float64)
    rates = np.asarray(full_band_rates_bps, dtype=np.float64)
    if assignment.shape != (task.users,) or rates.shape != (len(server_cpu_hz), task.users):
        raise ValueError("assignment/server dimensions are inconsistent")
    if np.any((assignment < 0) | (assignment > len(server_cpu_hz))):
        raise ValueError("assignment contains an unknown server")
    if np.any(server_cpu_hz <= 0) or np.any(rates <= 0):
        raise ValueError("server CPU and full-band rates must be positive")

    cpu_share = np.zeros(task.users, dtype=np.float64)
    bandwidth_share = np.zeros(task.users, dtype=np.float64)
    cpu_stationarity: list[float] = []
    bandwidth_stationarity: list[float] = []

    for server in range(len(server_cpu_hz)):
        ids = np.flatnonzero(assignment == server + 1)
        if not len(ids):
            continue
        cpu_coeff = task.gamma_time[ids] * task.cycles[ids] / server_cpu_hz[server]
        radio_coeff = (
            task.gamma_time[ids] * task.data_bits[ids]
            + task.gamma_energy[ids] * task.tx_power_w[ids] * task.data_bits[ids]
        ) / rates[server, ids]
        beta = np.sqrt(cpu_coeff)
        phi = np.sqrt(radio_coeff)
        if beta.sum() <= 0 or phi.sum() <= 0:
            raise ArithmeticError("invalid KKT coefficient sum")
        cpu_share[ids] = beta / beta.sum()
        bandwidth_share[ids] = phi / phi.sum()
        cpu_stationarity.extend((cpu_coeff / cpu_share[ids] ** 2).tolist())
        bandwidth_stationarity.extend((radio_coeff / bandwidth_share[ids] ** 2).tolist())

    delay = local_delay_s(task)
    energy = local_energy_j(task, local_kappa)
    remote = assignment > 0
    if np.any(remote):
        remote_delay = remote_delay_s(task, assignment, cpu_share, bandwidth_share, server_cpu_hz, rates)
        remote_energy = remote_ud_energy_j(task, assignment, bandwidth_share, rates)
        delay[remote] = remote_delay[remote]
        energy[remote] = remote_energy[remote]
    feasible = bool(
        np.all(np.isfinite(delay))
        and np.all(np.isfinite(energy))
        and (not enforce_all_remote_deadlines or np.all(delay[remote] <= task.deadline_s[remote] + 1e-10))
    )
    return ResourceAllocation(
        assignment=assignment.copy(),
        cpu_share=cpu_share,
        bandwidth_share=bandwidth_share,
        task_delay_s=delay,
        ud_energy_j=energy,
        feasible=feasible,
        kkt_cpu_residual=_relative_range(np.asarray(cpu_stationarity)),
        kkt_bandwidth_residual=_relative_range(np.asarray(bandwidth_stationarity)),
    )


def allocation_objective(task: TaskBatch, allocation: ResourceAllocation) -> float:
    return float(np.sum(task.gamma_time * allocation.task_delay_s + task.gamma_energy * allocation.ud_energy_j))

