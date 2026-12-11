from __future__ import annotations

import unittest

import numpy as np

from clean_room_ojtrta.game import SequentialBestResponse, potential_value, user_utility
from clean_room_ojtrta.models import VirtualQueues
from clean_room_ojtrta.resource_allocation import allocate_resources
from clean_room_ojtrta.tests.common import tiny_task


class ResourceAndGameTests(unittest.TestCase):
    def test_kkt_square_root_allocation_and_convex_optimum(self) -> None:
        task = tiny_task(users=3, data_bits=2e5, cycles_per_bit=700.0)
        assignment = np.ones(3, dtype=np.int64)
        server_cpu = np.array([30e9])
        rates = np.array([[25e6, 18e6, 12e6]])
        allocation = allocate_resources(task, assignment, server_cpu, rates, 1e-28)
        self.assertTrue(allocation.feasible)
        self.assertAlmostEqual(float(allocation.cpu_share.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(allocation.bandwidth_share.sum()), 1.0, places=12)
        self.assertLess(allocation.kkt_cpu_residual, 1e-12)
        self.assertLess(allocation.kkt_bandwidth_residual, 1e-12)

        cpu_coeff = task.gamma_time * task.cycles / server_cpu[0]
        radio_coeff = (
            task.gamma_time * task.data_bits
            + task.gamma_energy * task.tx_power_w * task.data_bits
        ) / rates[0]
        optimum = float(np.sum(cpu_coeff / allocation.cpu_share + radio_coeff / allocation.bandwidth_share))
        rng = np.random.default_rng(3)
        for _ in range(300):
            z = rng.dirichlet(np.ones(3))
            w = rng.dirichlet(np.ones(3))
            trial = float(np.sum(cpu_coeff / z + radio_coeff / w))
            self.assertGreaterEqual(trial + 1e-13, optimum)

    def test_best_response_converges_and_potential_is_monotone(self) -> None:
        task = tiny_task(users=5, data_bits=1.5e5, cycles_per_bit=600.0)
        server_cpu = np.array([30e9, 20e9])
        rates = np.vstack((np.full(5, 12e6), np.linspace(8e6, 18e6, 5)))
        queues = VirtualQueues(np.array([0.0]), np.array([0.0]))
        game = SequentialBestResponse(max_sweeps=100, tolerance=1e-12)
        result = game.solve(
            task, rates, server_cpu, 1e-28, queues, 10.0, 8.2e-9,
            np.random.default_rng(19),
        )
        self.assertTrue(result.converged)
        self.assertTrue(all(
            result.potential_trace[i + 1] <= result.potential_trace[i] + 1e-9
            for i in range(len(result.potential_trace) - 1)
        ))
        assignment = result.resources.assignment
        for user in range(task.users):
            current = user_utility(task, result.resources, user, queues.compute_j, 10.0, 8.2e-9)
            for owner in range(3):
                trial_assignment = assignment.copy()
                trial_assignment[user] = owner
                trial = allocate_resources(task, trial_assignment, server_cpu, rates, 1e-28)
                if trial.feasible:
                    trial_value = user_utility(task, trial, user, queues.compute_j, 10.0, 8.2e-9)
                    self.assertGreaterEqual(trial_value + 1e-10, current)

    def test_exact_potential_difference_matches_unilateral_utility_difference(self) -> None:
        task = tiny_task(users=5, data_bits=1.5e5, cycles_per_bit=600.0)
        server_cpu = np.array([30e9, 20e9])
        rates = np.vstack((np.full(5, 12e6), np.linspace(8e6, 18e6, 5)))
        queues = np.array([0.0])
        assignment = np.array([0, 1, 2, 1, 0], dtype=np.int64)
        base = allocate_resources(task, assignment, server_cpu, rates, 1e-28)
        base_potential = potential_value(
            task, assignment, rates, server_cpu, 1e-28, queues, 10.0, 8.2e-9
        )
        for user in range(task.users):
            base_utility = user_utility(task, base, user, queues, 10.0, 8.2e-9)
            for owner in range(3):
                trial_assignment = assignment.copy()
                trial_assignment[user] = owner
                trial = allocate_resources(task, trial_assignment, server_cpu, rates, 1e-28)
                if not trial.feasible:
                    continue
                trial_potential = potential_value(
                    task, trial_assignment, rates, server_cpu, 1e-28,
                    queues, 10.0, 8.2e-9
                )
                trial_utility = user_utility(task, trial, user, queues, 10.0, 8.2e-9)
                self.assertAlmostEqual(
                    trial_potential - base_potential,
                    trial_utility - base_utility,
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()

