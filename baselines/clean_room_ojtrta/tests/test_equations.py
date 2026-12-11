from __future__ import annotations

import unittest

import numpy as np

from clean_room_ojtrta.equations import (
    channel_snapshot,
    dbm_to_watt,
    local_delay_s,
    local_energy_j,
    minimum_synchronized_separation,
    propulsion_energy_j,
    rates_from_fixed_phi,
    suav_compute_energy_j,
    synchronized_path_min_distance,
    update_virtual_queues,
)
from clean_room_ojtrta.models import VirtualQueues
from clean_room_ojtrta.tests.common import config, tiny_task


class EquationTests(unittest.TestCase):
    def test_dbm_and_local_units(self) -> None:
        self.assertAlmostEqual(float(dbm_to_watt(20.0)), 0.1, places=14)
        self.assertAlmostEqual(float(dbm_to_watt(-30.0)), 1e-6, places=16)
        task = tiny_task(users=2, data_bits=1e6, cycles_per_bit=1000.0, user_cpu_hz=1e9)
        np.testing.assert_allclose(local_delay_s(task), np.ones(2))
        np.testing.assert_allclose(local_energy_j(task, 1e-28), np.full(2, 0.1))

    def test_suav_energy_coefficient_and_queues(self) -> None:
        task = tiny_task(users=2, data_bits=1e6, cycles_per_bit=1000.0)
        energy = suav_compute_energy_j(task, np.array([2, 0]), 1, 8.2e-9)
        np.testing.assert_allclose(energy, [8.2])
        with self.assertRaises(ValueError):
            suav_compute_energy_j(task, np.array([2, 0]), 1, 8.2e-27)
        updated = update_virtual_queues(
            VirtualQueues(np.array([0.2]), np.array([0.1])),
            np.array([0.3]), np.array([0.4]), np.array([1.0]), np.array([0.2])
        )
        np.testing.assert_allclose(updated.compute_j, [0.0])
        np.testing.assert_allclose(updated.propulsion_j, [0.3])

    def test_channel_phi_identity(self) -> None:
        cfg = config()
        task = tiny_task(users=3)
        rng = np.random.default_rng(17)
        suav = np.asarray(cfg.suav_initial_xy)
        snapshot = channel_snapshot(
            task, np.asarray(cfg.luav_xy), suav,
            cfg.luav_height_m, cfg.suav_height_m,
            cfg.luav_bandwidth_hz, cfg.suav_bandwidth_hz,
            cfg.channel, rng,
        )
        reconstructed = rates_from_fixed_phi(
            snapshot.phi_suav_m2, suav, task.user_xy,
            cfg.suav_height_m, cfg.suav_bandwidth_hz,
        )
        np.testing.assert_allclose(reconstructed, snapshot.full_band_rates_bps[1:], rtol=2e-14, atol=1e-8)
        self.assertTrue(np.all(snapshot.full_band_rates_bps > 0))

    def test_continuous_path_distance(self) -> None:
        distance = synchronized_path_min_distance(
            np.array([0.0, 0.0]), np.array([1.0, 1.0]),
            np.array([0.0, 1.0]), np.array([1.0, 0.0]),
        )
        self.assertAlmostEqual(distance, 0.0, places=14)
        current = np.array([[0.0, 0.0], [10.0, 0.0]])
        self.assertAlmostEqual(minimum_synchronized_separation(current, current), 10.0)

    def test_propulsion_energy_is_power_times_slot(self) -> None:
        cfg = config()
        current = np.asarray(cfg.suav_initial_xy)
        nxt = current.copy()
        energy = propulsion_energy_j(current, nxt, cfg.propulsion)
        self.assertEqual(energy.shape, (4,))
        self.assertTrue(np.all(energy > 0))


if __name__ == "__main__":
    unittest.main()

