from __future__ import annotations

import unittest

import numpy as np

from clean_room_ojtrta.frozen_ocm_adapter import (
    EXPECTED_OCM_SHA256,
    FrozenOCMAdapter,
)
from clean_room_ojtrta.models import TaskBatch
from clean_room_ojtrta.paired_evaluation import run_paired_episode
from clean_room_ojtrta.protocols import EvaluationProtocol
from clean_room_ojtrta.tests.common import ROOT, config


class FrozenOCMAdapterTests(unittest.TestCase):
    def test_injected_original_rates_are_numerically_identical_to_frozen_solve_slot(self) -> None:
        users = 8
        seed = 81001
        adapter = FrozenOCMAdapter(
            ROOT, users=users, slots=1, seed=seed,
            data_min_mbit=0.2, data_max_mbit=1.0,
            suav_cpu_ghz=20.0, carrier_hz=2e9,
        )
        module = adapter.module
        rng = np.random.default_rng(4)
        user_xy = rng.uniform(150.0, 850.0, (users, 2))
        velocity = rng.normal(0.0, 1.0, (users, 2))
        data = rng.uniform(0.2, 0.8, users) * 1e6
        eta = rng.uniform(500.0, 1500.0, users)
        user_cpu = rng.choice(np.array([1.0, 1.5, 2.0]) * 1e9, users)
        task = TaskBatch(
            data_bits=data,
            cycles_per_bit=eta,
            deadline_s=np.ones(users),
            user_cpu_hz=user_cpu,
            user_xy=user_xy,
            gamma_time=np.full(users, 0.7),
            gamma_energy=np.full(users, 0.3),
            tx_power_w=np.full(users, 0.1),
        )
        server_xy = np.array([
            [500.0, 500.0], [100.0, 100.0], [100.0, 900.0],
            [900.0, 900.0], [900.0, 100.0],
        ])
        rates = module.channel_rates(
            user_xy, server_xy,
            np.array([300.0, 100.0, 100.0, 100.0, 100.0]),
            np.array([10.0, 5.0, 5.0, 5.0, 5.0]) * 1e6,
            2e9,
        )
        direct = module.solve_slot(
            user_xy, velocity, server_xy, data, task.cycles, user_cpu,
            np.zeros(5), np.random.default_rng(99), adapter.spec,
        )
        wrapped = adapter.solve_slot(
            task, velocity, server_xy, rates, np.random.default_rng(99)
        )
        self.assertEqual(adapter.source_sha256, EXPECTED_OCM_SHA256)
        np.testing.assert_array_equal(wrapped["assignment"], direct["assignment"])
        for key, direct_key in (
            ("delay", "delay"), ("ud_energy", "ud_energy"),
            ("cpu_share", "cpu_share"), ("bandwidth_share", "bandwidth_share"),
            ("next_xy", "next_xy"), ("suav_energy", "suav_energy"),
        ):
            np.testing.assert_allclose(wrapped[key], direct[direct_key], rtol=0.0, atol=0.0)
        self.assertEqual(wrapped["cost"], direct["cost"])
        self.assertEqual(wrapped["nfe"], direct["nfe"])

    def test_one_slot_paired_framework_uses_shared_exogenous_trace(self) -> None:
        protocol = EvaluationProtocol(
            name="synthetic-paired-one-slot",
            task_mode="fixed",
            horizon=1,
            data_min_mbit=0.000001,
            data_axis_mbit=0.000001,
        )
        result = run_paired_episode(
            config(), protocol, users=4, seed=907,
            suav_cpu_ghz=20.0, project_root=str(ROOT),
        )
        self.assertTrue(result["shared_exogenous"]["task_mobility_fading_stream"])
        self.assertEqual(result["ocm_v1"]["source_sha256"], EXPECTED_OCM_SHA256)
        for controller in ("ojtrta", "ocm_v1"):
            for value in result[controller]["metrics"].values():
                self.assertTrue(np.isfinite(value))


if __name__ == "__main__":
    unittest.main()

