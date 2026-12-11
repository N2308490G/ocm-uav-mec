"""Equation-level implementation of the closed OJTRTA system model."""

from __future__ import annotations

import math

import numpy as np

from .config import ChannelConfig, PropulsionConfig
from .models import ChannelSnapshot, TaskBatch, VirtualQueues

LIGHT_SPEED_MPS = 299_792_458.0


def dbm_to_watt(dbm: float | np.ndarray) -> np.ndarray:
    return np.power(10.0, (np.asarray(dbm, dtype=np.float64) - 30.0) / 10.0)


def los_probability(horizontal_distance_m: np.ndarray, height_m: np.ndarray,
                    c1: float, c2: float) -> np.ndarray:
    horizontal = np.asarray(horizontal_distance_m, dtype=np.float64)
    height = np.asarray(height_m, dtype=np.float64)
    distance = np.sqrt(horizontal**2 + height**2)
    elevation_deg = np.degrees(np.arcsin(np.clip(height / distance, 0.0, 1.0)))
    return 1.0 / (1.0 + c1 * np.exp(-c2 * (elevation_deg - c1)))


def nakagami_power(rng: np.random.Generator, shape_m: float,
                   average_power: float, size: tuple[int, ...]) -> np.ndarray:
    """Draw |h|^2; Gamma(m, Ω/m) is equivalent to Nakagami amplitude."""
    return rng.gamma(shape=shape_m, scale=average_power / shape_m, size=size)


def large_scale_loss(distance_m: np.ndarray, carrier_hz: float,
                     attenuation_db: float) -> np.ndarray:
    distance = np.asarray(distance_m, dtype=np.float64)
    if np.any(distance <= 0):
        raise ValueError("link distance must be positive")
    attenuation = 10.0 ** (attenuation_db / 10.0)
    return (4.0 * np.pi * distance * carrier_hz / LIGHT_SPEED_MPS) ** 2 * attenuation


def draw_fading(number_servers: int, users: int, config: ChannelConfig,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    shape = (int(number_servers), int(users))
    if config.draw_order == "server_major_user_minor":
        h_los = nakagami_power(rng, config.nakagami_m_los, config.average_power_los, shape)
        h_nlos = nakagami_power(rng, config.nakagami_m_nlos, config.average_power_nlos, shape)
    else:
        h_los = nakagami_power(rng, config.nakagami_m_los, config.average_power_los, shape[::-1]).T
        h_nlos = nakagami_power(rng, config.nakagami_m_nlos, config.average_power_nlos, shape[::-1]).T
    return h_los, h_nlos


def channel_snapshot_from_fading(task: TaskBatch, luav_xy: np.ndarray,
                                 suav_xy: np.ndarray, luav_height_m: float,
                                 suav_height_m: float, luav_bandwidth_hz: float,
                                 suav_bandwidth_hz: float, config: ChannelConfig,
                                 fading_power_los: np.ndarray,
                                 fading_power_nlos: np.ndarray) -> ChannelSnapshot:
    servers = np.vstack((np.asarray(luav_xy, dtype=np.float64), np.asarray(suav_xy, dtype=np.float64)))
    heights = np.r_[luav_height_m, np.full(len(suav_xy), suav_height_m)]
    bandwidth = np.r_[luav_bandwidth_hz, np.full(len(suav_xy), suav_bandwidth_hz)]
    horizontal = np.linalg.norm(servers[:, None, :] - task.user_xy[None, :, :], axis=2)
    distance = np.sqrt(horizontal**2 + heights[:, None]**2)
    rho = los_probability(horizontal, heights[:, None], config.los_c1, config.los_c2)
    h_los = np.asarray(fading_power_los, dtype=np.float64)
    h_nlos = np.asarray(fading_power_nlos, dtype=np.float64)
    if h_los.shape != distance.shape or h_nlos.shape != distance.shape:
        raise ValueError("fading realization shape does not match server-user links")
    loss_los = large_scale_loss(distance, config.carrier_hz, config.attenuation_los_db)
    loss_nlos = large_scale_loss(distance, config.carrier_hz, config.attenuation_nlos_db)
    gain = rho * h_los / loss_los + (1.0 - rho) * h_nlos / loss_nlos
    noise_w = float(dbm_to_watt(config.noise_dbm))
    snr = task.tx_power_w[None, :] * gain / noise_w
    rates = bandwidth[:, None] * np.log2(1.0 + snr)
    # P2 writes SNR as phi/(horizontal^2 + H^2); this preserves the current
    # realization exactly while keeping the fading draw fixed during Stage 2.
    phi = snr[1:] * distance[1:] ** 2
    return ChannelSnapshot(rates, rho, h_los, h_nlos, phi)


def channel_snapshot(task: TaskBatch, luav_xy: np.ndarray, suav_xy: np.ndarray,
                     luav_height_m: float, suav_height_m: float,
                     luav_bandwidth_hz: float, suav_bandwidth_hz: float,
                     config: ChannelConfig, rng: np.random.Generator) -> ChannelSnapshot:
    fading_los, fading_nlos = draw_fading(len(suav_xy) + 1, task.users, config, rng)
    return channel_snapshot_from_fading(
        task, luav_xy, suav_xy, luav_height_m, suav_height_m,
        luav_bandwidth_hz, suav_bandwidth_hz, config, fading_los, fading_nlos,
    )


def rates_from_fixed_phi(phi_suav_m2: np.ndarray, suav_xy: np.ndarray,
                         user_xy: np.ndarray, height_m: float,
                         bandwidth_hz: float) -> np.ndarray:
    horizontal2 = np.sum((np.asarray(suav_xy)[:, None, :] - np.asarray(user_xy)[None, :, :]) ** 2, axis=2)
    return bandwidth_hz * np.log2(1.0 + np.asarray(phi_suav_m2) / (horizontal2 + height_m**2))


def local_delay_s(task: TaskBatch) -> np.ndarray:
    return task.cycles / task.user_cpu_hz


def local_energy_j(task: TaskBatch, kappa: float) -> np.ndarray:
    # k f^3 * (cycles/f) = k f^2 cycles.
    return kappa * task.user_cpu_hz**2 * task.cycles


def remote_delay_s(task: TaskBatch, assignment: np.ndarray,
                   cpu_share: np.ndarray, bandwidth_share: np.ndarray,
                   server_cpu_hz: np.ndarray, full_band_rates_bps: np.ndarray) -> np.ndarray:
    assignment = np.asarray(assignment, dtype=np.int64)
    delay = np.zeros(task.users, dtype=np.float64)
    remote = np.flatnonzero(assignment > 0)
    if len(remote):
        server_index = assignment[remote] - 1
        delay[remote] = (
            task.cycles[remote] / (cpu_share[remote] * server_cpu_hz[server_index])
            + task.data_bits[remote] / (bandwidth_share[remote] * full_band_rates_bps[server_index, remote])
        )
    return delay


def remote_ud_energy_j(task: TaskBatch, assignment: np.ndarray,
                       bandwidth_share: np.ndarray, full_band_rates_bps: np.ndarray) -> np.ndarray:
    assignment = np.asarray(assignment, dtype=np.int64)
    energy = np.zeros(task.users, dtype=np.float64)
    remote = np.flatnonzero(assignment > 0)
    if len(remote):
        server_index = assignment[remote] - 1
        energy[remote] = (
            task.tx_power_w[remote] * task.data_bits[remote]
            / (bandwidth_share[remote] * full_band_rates_bps[server_index, remote])
        )
    return energy


def suav_compute_energy_j(task: TaskBatch, assignment: np.ndarray,
                          number_suav: int, energy_per_cycle_j: float = 8.2e-9) -> np.ndarray:
    if abs(float(energy_per_cycle_j) - 8.2e-9) > 1e-18:
        raise ValueError("closed SUAV computation coefficient must be 8.2e-9 J/cycle")
    result = np.zeros(number_suav, dtype=np.float64)
    for n in range(number_suav):
        result[n] = energy_per_cycle_j * task.cycles[np.asarray(assignment) == n + 2].sum()
    return result


def propulsion_power_w(speed_mps: np.ndarray | float, config: PropulsionConfig) -> np.ndarray:
    speed = np.asarray(speed_mps, dtype=np.float64)
    if np.any(speed < 0):
        raise ValueError("speed must be non-negative")
    induced = np.sqrt(np.sqrt(config.c3 + speed**4 / 4.0) - speed**2 / 2.0)
    return (
        config.c1 * (1.0 + 3.0 * speed**2 / config.rotor_tip_speed_mps**2)
        + config.c2 * induced
        + config.c4 * speed**3
    )


def propulsion_energy_j(current_xy: np.ndarray, next_xy: np.ndarray,
                        config: PropulsionConfig) -> np.ndarray:
    speed = np.linalg.norm(np.asarray(next_xy) - np.asarray(current_xy), axis=1) / config.slot_duration_s
    return propulsion_power_w(speed, config) * config.slot_duration_s


def update_virtual_queues(queues: VirtualQueues, compute_energy_j: np.ndarray,
                          propulsion_energy_j_value: np.ndarray,
                          compute_budget_j: np.ndarray,
                          propulsion_budget_j: np.ndarray) -> VirtualQueues:
    compute = np.maximum(queues.compute_j + np.asarray(compute_energy_j) - np.asarray(compute_budget_j), 0.0)
    propulsion = np.maximum(
        queues.propulsion_j + np.asarray(propulsion_energy_j_value) - np.asarray(propulsion_budget_j), 0.0
    )
    return VirtualQueues(compute, propulsion)


def synchronized_path_min_distance(p0: np.ndarray, p1: np.ndarray,
                                   q0: np.ndarray, q1: np.ndarray) -> float:
    relative = np.asarray(p0) - np.asarray(q0)
    delta = (np.asarray(p1) - np.asarray(p0)) - (np.asarray(q1) - np.asarray(q0))
    denominator = float(np.dot(delta, delta))
    alpha = 0.0 if denominator <= 1e-18 else float(np.clip(-np.dot(relative, delta) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(relative + alpha * delta))


def minimum_synchronized_separation(current_xy: np.ndarray, next_xy: np.ndarray) -> float:
    current = np.asarray(current_xy, dtype=np.float64)
    nxt = np.asarray(next_xy, dtype=np.float64)
    if len(current) < 2:
        return math.inf
    return min(
        synchronized_path_min_distance(current[i], nxt[i], current[j], nxt[j])
        for i in range(len(current)) for j in range(i + 1, len(current))
    )

