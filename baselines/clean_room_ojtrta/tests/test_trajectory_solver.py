from __future__ import annotations

import unittest

import numpy as np

from clean_room_ojtrta.models import (
    ResourceAllocation,
    Stage1Decision,
    VirtualQueues,
)
from clean_room_ojtrta.tests.common import one_suav_config, tiny_task
from clean_room_ojtrta.trajectory import (
    SCATrajectorySolver,
    convex_quadratic_tangent,
    induced_constraint_lower,
    induced_xi,
    rate_log_lower,
    rate_log_true,
    separation_squared_lower,
)


class TrajectoryTests(unittest.TestCase):
    def test_global_lower_bounds_touch_reference(self) -> None:
        point = np.array([[4.0, 2.0]])
        reference = np.array([[3.0, 1.0]])
        center = np.array([[0.0, 0.0]])
        true_quadratic = np.sum((point - center) ** 2, axis=-1)
        lower = convex_quadratic_tangent(point, reference, center)
        self.assertLessEqual(float(lower[0]), float(true_quadratic[0]) + 1e-12)
        touched = convex_quadratic_tangent(reference, reference, center)
        self.assertAlmostEqual(float(touched[0]), float(np.sum(reference**2)), places=12)

        user = np.array([[8.0, 2.0]])
        phi = np.array([5e5])
        lower_rate = rate_log_lower(point, user, phi, 100.0, reference)
        true_rate = rate_log_true(point, user, phi, 100.0)
        self.assertLessEqual(float(lower_rate[0]), float(true_rate[0]) + 1e-12)
        np.testing.assert_allclose(
            rate_log_lower(reference, user, phi, 100.0, reference),
            rate_log_true(reference, user, phi, 100.0),
            atol=1e-12,
        )

        q_i, q_j = np.array([3.0, 1.0]), np.array([0.0, 0.0])
        r_i, r_j = np.array([2.0, 1.0]), np.array([0.0, 0.0])
        sep_lower = separation_squared_lower(q_i, q_j, r_i, r_j)
        self.assertLessEqual(sep_lower, float(np.sum((q_i - q_j) ** 2)) + 1e-12)

    def test_induced_constraint_tangent(self) -> None:
        current = np.array([[0.0, 0.0]])
        q_ref = np.array([[2.0, 0.0]])
        speed_ref = np.array([2.0])
        xi_ref = induced_xi(speed_ref, 263.4)
        lower = induced_constraint_lower(q_ref, xi_ref, q_ref, xi_ref, current, 1.0)
        expected = xi_ref**2 + speed_ref**2
        np.testing.assert_allclose(lower, expected, atol=1e-12)

    def test_sca_returns_a_physically_feasible_one_suav_decision(self) -> None:
        cfg = one_suav_config()
        task = tiny_task(users=1, data_bits=2e5, cycles_per_bit=500.0)
        allocation = ResourceAllocation(
            assignment=np.array([2], dtype=np.int64),
            cpu_share=np.array([1.0]),
            bandwidth_share=np.array([1.0]),
            task_delay_s=np.array([0.2]),
            ud_energy_j=np.array([0.01]),
            feasible=True,
            kkt_cpu_residual=0.0,
            kkt_bandwidth_residual=0.0,
        )
        stage1 = Stage1Decision(
            resources=allocation,
            converged=True,
            sweeps=1,
            potential_trace=(1.0,),
            accepted_moves=1,
        )
        solver = SCATrajectorySolver(cfg)
        result = solver.solve(
            task,
            np.array([[100.0, 100.0]]),
            stage1,
            np.array([[1e6]]),
            VirtualQueues(np.array([0.0]), np.array([1.0])),
        )
        self.assertTrue(result.success)
        self.assertLessEqual(result.maximum_speed_mps, cfg.max_speed_mps + 1e-6)
        self.assertGreaterEqual(result.minimum_separation_m, cfg.min_separation_m)
        self.assertTrue(np.all(np.isfinite(result.next_suav_xy)))


if __name__ == "__main__":
    unittest.main()

