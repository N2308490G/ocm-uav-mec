from __future__ import annotations

import unittest

import numpy as np

from clean_room_ojtrta.metrics import MetricAccumulator
from clean_room_ojtrta.formal_60cell import build_manifest
from clean_room_ojtrta.models import NetworkState, VirtualQueues
from clean_room_ojtrta.protocols import (
    EvaluationProtocol,
    assert_development_seed,
    protocol_a,
    protocol_b,
    scenario_grid,
)
from clean_room_ojtrta.solver import OJTRTASolver
from clean_room_ojtrta.tests.common import config, tiny_task


class SolverMetricProtocolTests(unittest.TestCase):
    def test_protocols_and_grid_are_frozen(self) -> None:
        a, b = protocol_a(0.8), protocol_b(0.8)
        self.assertEqual((a.task_mode, a.horizon), ("uniform_upper", 100))
        self.assertEqual((b.task_mode, b.horizon), ("fixed", 80))
        rng = np.random.default_rng(1)
        values = a.sample_data_bits(rng, 1000)
        self.assertGreaterEqual(float(values.min()), 0.2e6)
        self.assertLessEqual(float(values.max()), 0.8e6)
        np.testing.assert_allclose(b.sample_data_bits(rng, 4), np.full(4, 0.8e6))
        self.assertEqual(len(scenario_grid()), 15)
        with self.assertRaises(ValueError):
            assert_development_seed(86111001)

    def test_formal_manifest_has_sixty_metric_cells_per_protocol(self) -> None:
        from clean_room_ojtrta.tests.common import SYNTHETIC_CONFIG
        manifest = build_manifest(SYNTHETIC_CONFIG, (101, 102), "alignment")
        self.assertEqual(manifest["metric_cells_per_protocol"], 60)
        self.assertEqual(len(manifest["cells"]), 120)
        self.assertEqual(len(manifest["scenarios"]), 15)
        self.assertFalse(manifest["author_or_third_party_optimizer_executed"])

    def test_four_step_chronology_and_metric_identity(self) -> None:
        cfg = config()
        solver = OJTRTASolver(cfg)
        task = tiny_task(users=3, data_bits=1000.0, cycles_per_bit=100.0, user_cpu_hz=2e9)
        state = NetworkState(
            luav_xy=np.asarray(cfg.luav_xy),
            suav_xy=np.asarray(cfg.suav_initial_xy),
            queues=VirtualQueues(np.zeros(4), np.zeros(4)),
            slot=0,
        )
        outcome = solver.solve_slot(
            state, task, np.random.default_rng(5), np.random.default_rng(6)
        )
        self.assertEqual(outcome.chronology, solver.CHRONOLOGY)
        self.assertEqual(outcome.next_state.slot, 1)
        self.assertTrue(np.all(outcome.next_state.queues.compute_j >= 0))
        self.assertTrue(np.all(outcome.next_state.queues.propulsion_j >= 0))
        self.assertTrue(outcome.stage1.converged)
        self.assertTrue(outcome.stage2.success)
        accumulator = MetricAccumulator()
        accumulator.add(outcome, cfg.gamma_time, cfg.gamma_energy)
        summary = accumulator.summary()
        expected_cost = float(np.sum(cfg.gamma_time * outcome.task_delay_s + cfg.gamma_energy * outcome.ud_energy_j))
        self.assertAlmostEqual(summary["ud_total_cost"], expected_cost, places=12)
        self.assertAlmostEqual(summary["mean_task_delay_s"], float(np.mean(outcome.task_delay_s)), places=12)
        self.assertAlmostEqual(summary["ud_cumulative_energy_j"], float(np.sum(outcome.ud_energy_j)), places=12)


if __name__ == "__main__":
    unittest.main()

