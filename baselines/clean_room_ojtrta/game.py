"""Sequential best response for the finite exact-potential offloading game."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import ResourceAllocation, Stage1Decision, TaskBatch, VirtualQueues
from .resource_allocation import allocate_resources


def _server_beta_phi(task: TaskBatch, full_band_rates_bps: np.ndarray,
                     server_cpu_hz: np.ndarray, assignment: np.ndarray,
                     server: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.flatnonzero(assignment == server + 1)
    if not len(ids):
        return ids, np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    beta = np.sqrt(task.gamma_time[ids] * task.cycles[ids] / server_cpu_hz[server])
    phi = np.sqrt(
        (task.gamma_time[ids] * task.data_bits[ids]
         + task.gamma_energy[ids] * task.tx_power_w[ids] * task.data_bits[ids])
        / full_band_rates_bps[server, ids]
    )
    return ids, beta, phi


def potential_value(task: TaskBatch, assignment: np.ndarray,
                    full_band_rates_bps: np.ndarray, server_cpu_hz: np.ndarray,
                    local_kappa: float, compute_queue_j: np.ndarray,
                    lyapunov_v: float, suav_energy_per_cycle_j: float) -> float:
    """Evaluate the exact potential written in author-v2 ``eq.PF``.

    Server 0 in ``server_cpu_hz`` is the LUAV.  Assignment 1 selects LUAV and
    assignments 2..S select SUAVs.
    """
    assignment = np.asarray(assignment, dtype=np.int64)
    local_delay = task.cycles / task.user_cpu_hz
    local_energy = local_kappa * task.user_cpu_hz**2 * task.cycles
    value = float(np.sum(
        (task.gamma_time * local_delay + task.gamma_energy * local_energy)[assignment == 0]
    ))
    for server in range(len(server_cpu_hz)):
        ids, beta, phi = _server_beta_phi(task, full_band_rates_bps, server_cpu_hz, assignment, server)
        if not len(ids):
            continue
        # User indices define the j<=i ordering in the paper's potential.
        order = np.argsort(ids, kind="stable")
        ordered_ids = ids[order]
        ordered_beta = beta[order]
        ordered_phi = phi[order]
        value += float(np.sum(ordered_beta * np.cumsum(ordered_beta)))
        value += float(np.sum(ordered_phi * np.cumsum(ordered_phi)))
        if server > 0:
            value += float(
                compute_queue_j[server - 1] / lyapunov_v
                * suav_energy_per_cycle_j * task.cycles[ordered_ids].sum()
            )
    return value


def user_utility(task: TaskBatch, allocation: ResourceAllocation, user: int,
                 compute_queue_j: np.ndarray, lyapunov_v: float,
                 suav_energy_per_cycle_j: float) -> float:
    owner = int(allocation.assignment[user])
    value = float(
        task.gamma_time[user] * allocation.task_delay_s[user]
        + task.gamma_energy[user] * allocation.ud_energy_j[user]
    )
    if owner >= 2:
        value += float(
            compute_queue_j[owner - 2] / lyapunov_v
            * suav_energy_per_cycle_j * task.cycles[user]
        )
    return value


@dataclass
class SequentialBestResponse:
    max_sweeps: int
    tolerance: float

    def solve(self, task: TaskBatch, full_band_rates_bps: np.ndarray,
              server_cpu_hz: np.ndarray, local_kappa: float,
              queues: VirtualQueues, lyapunov_v: float,
              suav_energy_per_cycle_j: float, rng: np.random.Generator,
              initial_assignment: np.ndarray | None = None) -> Stage1Decision:
        assignment = (
            np.zeros(task.users, dtype=np.int64)
            if initial_assignment is None
            else np.asarray(initial_assignment, dtype=np.int64).copy()
        )
        if assignment.shape != (task.users,):
            raise ValueError("initial assignment shape mismatch")
        current = allocate_resources(
            task, assignment, server_cpu_hz, full_band_rates_bps, local_kappa
        )
        if not current.feasible:
            raise ArithmeticError("all-local initial profile should be feasible")
        potential_trace = [potential_value(
            task, assignment, full_band_rates_bps, server_cpu_hz, local_kappa,
            queues.compute_j, lyapunov_v, suav_energy_per_cycle_j
        )]
        accepted = 0
        converged = False
        sweeps = 0
        for sweep in range(self.max_sweeps):
            sweeps = sweep + 1
            changed = False
            for user in range(task.users):
                current_utility = user_utility(
                    task, current, user, queues.compute_j, lyapunov_v,
                    suav_energy_per_cycle_j
                )
                candidates: list[tuple[float, int, ResourceAllocation]] = []
                for owner in range(len(server_cpu_hz) + 1):
                    trial_assignment = assignment.copy()
                    trial_assignment[user] = owner
                    trial = allocate_resources(
                        task, trial_assignment, server_cpu_hz,
                        full_band_rates_bps, local_kappa
                    )
                    if trial.feasible:
                        candidates.append((
                            user_utility(
                                task, trial, user, queues.compute_j, lyapunov_v,
                                suav_energy_per_cycle_j
                            ), owner, trial
                        ))
                if not candidates:
                    raise ArithmeticError("best-response set is empty")
                best_value = min(item[0] for item in candidates)
                best = [item for item in candidates if abs(item[0] - best_value) <= self.tolerance]
                # Preserve the current owner on ties; otherwise use a seeded tie
                # selection, matching the paper's random best-response rule.
                same_owner = [item for item in best if item[1] == assignment[user]]
                chosen = same_owner[0] if same_owner else best[int(rng.integers(len(best)))]
                if chosen[0] < current_utility - self.tolerance:
                    old_potential = potential_trace[-1]
                    assignment[user] = chosen[1]
                    current = chosen[2]
                    new_potential = potential_value(
                        task, assignment, full_band_rates_bps, server_cpu_hz,
                        local_kappa, queues.compute_j, lyapunov_v,
                        suav_energy_per_cycle_j
                    )
                    if new_potential > old_potential + 1e-9:
                        raise AssertionError("accepted best response increased the exact potential")
                    potential_trace.append(new_potential)
                    accepted += 1
                    changed = True
            if not changed:
                converged = True
                break
        return Stage1Decision(
            resources=current,
            converged=converged,
            sweeps=sweeps,
            potential_trace=tuple(potential_trace),
            accepted_moves=accepted,
        )

