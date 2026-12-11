"""Checkpointable CPU-only episode runner for the clean-room scaffold."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .config import OJTRTAConfig, assert_formal_execution_allowed
from .metrics import MetricAccumulator
from .models import NetworkState, TaskBatch, VirtualQueues
from .protocols import EvaluationProtocol, assert_development_seed, sample_cycles_per_bit
from .solver import OJTRTASolver


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _reflect(xy: np.ndarray, velocity: np.ndarray, area_m: float) -> tuple[np.ndarray, np.ndarray]:
    raw = xy + velocity
    period = np.mod(raw, 2.0 * area_m)
    reflected = np.where(period <= area_m, period, 2.0 * area_m - period)
    sign = np.where(period <= area_m, 1.0, -1.0)
    return reflected, velocity * sign


def _initial_users(config: OJTRTAConfig, rng: np.random.Generator,
                   users: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spatial = config.initialization.user_spatial_distribution
    headings = config.initialization.initial_heading_distribution
    if spatial == "uniform_square":
        xy = rng.uniform(0.0, config.area_m, (users, 2))
    elif spatial == "fixed_center":
        xy = np.full((users, 2), config.area_m / 2.0, dtype=np.float64)
    else:
        raise ValueError(f"unsupported user_spatial_distribution: {spatial}")
    if headings == "uniform_0_2pi":
        angle = rng.uniform(0.0, 2.0 * np.pi, users)
    elif headings == "zero":
        angle = np.zeros(users, dtype=np.float64)
    else:
        raise ValueError(f"unsupported initial_heading_distribution: {headings}")
    mean_velocity = np.column_stack((np.cos(angle), np.sin(angle)))
    velocity = mean_velocity.copy()
    user_cpu = rng.choice(np.array([1.0, 1.5, 2.0]) * 1e9, users)
    return xy, velocity, mean_velocity, user_cpu


def _update_mobility(config: OJTRTAConfig, xy: np.ndarray,
                     velocity: np.ndarray, mean_velocity: np.ndarray,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if config.initialization.boundary_rule != "reflecting_square":
        raise ValueError(f"unsupported boundary_rule: {config.initialization.boundary_rule}")
    xy, reflected_velocity = _reflect(xy, velocity, config.area_m)
    alpha = 0.9
    sigma = 2.0
    innovation = rng.normal(0.0, sigma, velocity.shape)
    velocity = alpha * reflected_velocity + (1.0 - alpha) * mean_velocity + np.sqrt(1.0 - alpha**2) * innovation
    return xy, velocity


def _fingerprint(config_path: Path, protocol: EvaluationProtocol,
                 users: int, seed: int) -> str:
    digest = hashlib.sha256()
    digest.update(config_path.read_bytes())
    digest.update(json.dumps(protocol.__dict__, sort_keys=True).encode())
    digest.update(f"{users}:{seed}".encode())
    return digest.hexdigest()


def run_episode(config: OJTRTAConfig, config_path: str | Path,
                protocol: EvaluationProtocol, users: int, seed: int,
                checkpoint_path: str | Path | None = None,
                max_new_slots: int | None = None,
                project_root: str | Path | None = None) -> dict[str, Any]:
    """Run or resume one episode.

    Formal mode invokes the machine gate before constructing any random state.
    This runner is not called by the current project while the gate is closed.
    """
    assert_development_seed(seed)
    if config.execution_mode == "formal":
        if project_root is None:
            raise ValueError("project_root is required in formal mode")
        assert_formal_execution_allowed(config, project_root)
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    config_path = Path(config_path)
    fingerprint = _fingerprint(config_path, protocol, users, seed)

    if checkpoint and checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["fingerprint"] != fingerprint:
            raise ValueError("checkpoint fingerprint mismatch")
        physical = np.random.default_rng()
        channel_rng = np.random.default_rng()
        game_rng = np.random.default_rng()
        physical.bit_generator.state = state["physical_rng"]
        channel_rng.bit_generator.state = state["channel_rng"]
        game_rng.bit_generator.state = state["game_rng"]
        xy = np.asarray(state["user_xy"], dtype=np.float64)
        velocity = np.asarray(state["velocity"], dtype=np.float64)
        mean_velocity = np.asarray(state["mean_velocity"], dtype=np.float64)
        user_cpu = np.asarray(state["user_cpu_hz"], dtype=np.float64)
        network = NetworkState(
            luav_xy=np.asarray(state["network"]["luav_xy"]),
            suav_xy=np.asarray(state["network"]["suav_xy"]),
            queues=VirtualQueues(
                np.asarray(state["network"]["compute_queue_j"]),
                np.asarray(state["network"]["propulsion_queue_j"]),
            ),
            slot=int(state["next_slot"]),
        )
        rows = list(state["rows"])
    else:
        physical = np.random.default_rng(int(seed))
        channel_rng = np.random.default_rng(int(seed) ^ 0x0A771A)
        game_rng = np.random.default_rng(int(seed) ^ 0x6D5544)
        xy, velocity, mean_velocity, user_cpu = _initial_users(config, physical, users)
        network = NetworkState(
            luav_xy=np.asarray(config.luav_xy),
            suav_xy=np.asarray(config.suav_initial_xy),
            queues=VirtualQueues(
                np.zeros(config.number_suav), np.zeros(config.number_suav)
            ),
            slot=0,
        )
        rows: list[dict[str, Any]] = []

    solver = OJTRTASolver(config)
    end = protocol.horizon if max_new_slots is None else min(protocol.horizon, network.slot + max_new_slots)
    for slot in range(network.slot, end):
        data_bits = protocol.sample_data_bits(physical, users)
        cycles_per_bit = sample_cycles_per_bit(physical, users, config.cycles)
        task = TaskBatch(
            data_bits=data_bits,
            cycles_per_bit=cycles_per_bit,
            deadline_s=np.full(users, config.deadline_s),
            user_cpu_hz=user_cpu,
            user_xy=xy,
            gamma_time=np.full(users, config.gamma_time),
            gamma_energy=np.full(users, config.gamma_energy),
            tx_power_w=np.full(users, config.channel.tx_power_w),
        )
        outcome = solver.solve_slot(network, task, channel_rng, game_rng)
        rows.append({
            "slot": slot,
            "ud_total_cost": float(np.sum(config.gamma_time * outcome.task_delay_s + config.gamma_energy * outcome.ud_energy_j)),
            "mean_task_delay_s": float(np.mean(outcome.task_delay_s)),
            "ud_total_energy_j": float(np.sum(outcome.ud_energy_j)),
            "suav_mean_energy_j": float(np.mean(outcome.suav_compute_energy_j + outcome.suav_propulsion_energy_j)),
            "maximum_remote_service_s": float(np.max(outcome.task_delay_s[outcome.assignment > 0])) if np.any(outcome.assignment > 0) else 0.0,
            "controller_wall_s": float(outcome.controller_wall_s),
            "stage1_sweeps": outcome.stage1.sweeps,
            "stage1_accepted_moves": outcome.stage1.accepted_moves,
            "stage2_iterations": outcome.stage2.iterations,
            "maximum_speed_mps": outcome.stage2.maximum_speed_mps,
            "minimum_separation_m": outcome.stage2.minimum_separation_m,
            "maximum_compute_queue_j": float(np.max(outcome.next_state.queues.compute_j)),
            "maximum_propulsion_queue_j": float(np.max(outcome.next_state.queues.propulsion_j)),
        })
        network = outcome.next_state
        xy, velocity = _update_mobility(config, xy, velocity, mean_velocity, physical)
        if checkpoint:
            _atomic_json(checkpoint, {
                "fingerprint": fingerprint,
                "protocol": protocol.__dict__,
                "users": users,
                "seed": seed,
                "next_slot": network.slot,
                "user_xy": xy.tolist(),
                "velocity": velocity.tolist(),
                "mean_velocity": mean_velocity.tolist(),
                "user_cpu_hz": user_cpu.tolist(),
                "network": {
                    "luav_xy": network.luav_xy.tolist(),
                    "suav_xy": network.suav_xy.tolist(),
                    "compute_queue_j": network.queues.compute_j.tolist(),
                    "propulsion_queue_j": network.queues.propulsion_j.tolist(),
                },
                "physical_rng": physical.bit_generator.state,
                "channel_rng": channel_rng.bit_generator.state,
                "game_rng": game_rng.bit_generator.state,
                "rows": rows,
            })

    accumulator = MetricAccumulator()
    accumulator.slot_total_cost = [float(row["ud_total_cost"]) for row in rows]
    accumulator.slot_mean_delay = [float(row["mean_task_delay_s"]) for row in rows]
    accumulator.slot_ud_energy = [float(row["ud_total_energy_j"]) for row in rows]
    accumulator.slot_suav_mean_energy = [float(row["suav_mean_energy_j"]) for row in rows]
    return {
        "protocol": protocol.__dict__,
        "users": users,
        "seed": seed,
        "completed_slots": len(rows),
        "requested_slots": protocol.horizon,
        "complete": len(rows) == protocol.horizon,
        "metrics": accumulator.summary(),
        "maximum_serial_control_service_s": max(
            (row["controller_wall_s"] + row["maximum_remote_service_s"] for row in rows), default=0.0
        ),
        "rows": rows,
    }

