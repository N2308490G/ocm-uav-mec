"""Four-step mixed-causal OJTRTA slot solver."""

from __future__ import annotations

import time

import numpy as np

from .config import OJTRTAConfig
from .equations import (
    channel_snapshot,
    local_delay_s,
    local_energy_j,
    minimum_synchronized_separation,
    propulsion_energy_j,
    rates_from_fixed_phi,
    remote_delay_s,
    remote_ud_energy_j,
    suav_compute_energy_j,
    update_virtual_queues,
)
from .game import SequentialBestResponse
from .models import ChannelSnapshot, NetworkState, SlotOutcome, TaskBatch
from .trajectory import SCATrajectorySolver


class OJTRTASolver:
    """Independent implementation of the source-closed Algorithm 3 chronology."""

    CHRONOLOGY = (
        "step1_current_q_association_offloading_resources",
        "step2_fixed_stage1_next_q_trajectory",
        "step3_service_and_move",
        "step4_update_compute_and_propulsion_virtual_queues",
    )

    def __init__(self, config: OJTRTAConfig):
        self.config = config
        self.game = SequentialBestResponse(config.game_max_sweeps, config.game_tolerance)
        self.trajectory = SCATrajectorySolver(config)

    @property
    def server_cpu_hz(self) -> np.ndarray:
        return np.r_[self.config.luav_cpu_hz, np.full(self.config.number_suav, self.config.suav_cpu_hz)]

    def solve_slot(self, state: NetworkState, task: TaskBatch,
                   channel_rng: np.random.Generator,
                   game_rng: np.random.Generator,
                   channel_override: ChannelSnapshot | None = None) -> SlotOutcome:
        if len(state.suav_xy) != self.config.number_suav:
            raise ValueError("state/config SUAV count mismatch")
        start = time.perf_counter()

        # Step 1: association, offloading, and KKT resource allocation at q(t).
        snapshot = channel_override or channel_snapshot(
            task, state.luav_xy, state.suav_xy,
            self.config.luav_height_m, self.config.suav_height_m,
            self.config.luav_bandwidth_hz, self.config.suav_bandwidth_hz,
            self.config.channel, channel_rng,
        )
        if snapshot.full_band_rates_bps.shape != (self.config.number_suav + 1, task.users):
            raise ValueError("channel override shape mismatch")
        stage1 = self.game.solve(
            task, snapshot.full_band_rates_bps, self.server_cpu_hz,
            self.config.local_kappa, state.queues,
            self.config.energy.lyapunov_v,
            self.config.suav_energy_per_cycle_j, game_rng,
        )
        if not stage1.converged:
            raise ArithmeticError("best-response game did not reach a fixed point")

        # Step 2: freeze Step-1 decisions and solve q(t+1).
        stage2 = self.trajectory.solve(
            task, state.suav_xy, stage1, snapshot.phi_suav_m2, state.queues
        )

        # Step 3: execute the fixed allocation using the Stage-2 next-position
        # radio expression for SUAV links.  LUAV is fixed.
        final_rates = snapshot.full_band_rates_bps.copy()
        final_rates[1:] = rates_from_fixed_phi(
            snapshot.phi_suav_m2, stage2.next_suav_xy,
            task.user_xy, self.config.suav_height_m,
            self.config.suav_bandwidth_hz,
        )
        assignment = stage1.resources.assignment
        delay = local_delay_s(task)
        ud_energy = local_energy_j(task, self.config.local_kappa)
        remote = assignment > 0
        if np.any(remote):
            final_remote_delay = remote_delay_s(
                task, assignment, stage1.resources.cpu_share,
                stage1.resources.bandwidth_share, self.server_cpu_hz, final_rates
            )
            final_remote_energy = remote_ud_energy_j(
                task, assignment, stage1.resources.bandwidth_share, final_rates
            )
            delay[remote] = final_remote_delay[remote]
            ud_energy[remote] = final_remote_energy[remote]
        if np.any(delay[remote] > task.deadline_s[remote] + 1e-8):
            raise ArithmeticError("Stage-2 executed service violates a remote-task deadline")
        compute_energy = suav_compute_energy_j(
            task, assignment, self.config.number_suav,
            self.config.suav_energy_per_cycle_j,
        )
        propulsion_energy = propulsion_energy_j(
            state.suav_xy, stage2.next_suav_xy, self.config.propulsion
        )

        # Step 4: update only the two virtual energy queues after service/motion.
        queues = update_virtual_queues(
            state.queues, compute_energy, propulsion_energy,
            np.asarray(self.config.energy.compute_budget_j),
            np.asarray(self.config.energy.propulsion_budget_j),
        )
        next_state = NetworkState(
            luav_xy=state.luav_xy.copy(),
            suav_xy=stage2.next_suav_xy.copy(),
            queues=queues,
            slot=state.slot + 1,
        )
        if minimum_synchronized_separation(state.suav_xy, next_state.suav_xy) < self.config.min_separation_m - 1e-7:
            raise AssertionError("continuous path safety invariant failed")
        return SlotOutcome(
            slot=state.slot,
            chronology=self.CHRONOLOGY,
            assignment=assignment.copy(),
            cpu_share=stage1.resources.cpu_share.copy(),
            bandwidth_share=stage1.resources.bandwidth_share.copy(),
            task_delay_s=delay,
            ud_energy_j=ud_energy,
            suav_compute_energy_j=compute_energy,
            suav_propulsion_energy_j=propulsion_energy,
            next_state=next_state,
            stage1=stage1,
            stage2=stage2,
            controller_wall_s=time.perf_counter() - start,
        )

