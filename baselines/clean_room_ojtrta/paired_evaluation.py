"""Same-exogenous-input paired OJTRTA / frozen OCM-v1 episode scaffold."""

from __future__ import annotations

import dataclasses

import numpy as np

from .config import OJTRTAConfig, assert_formal_execution_allowed, ProtocolGateError
from .episode import _initial_users, _update_mobility
from .equations import channel_snapshot_from_fading, draw_fading
from .frozen_ocm_adapter import FrozenOCMAdapter
from .models import NetworkState, TaskBatch, VirtualQueues
from .protocols import EvaluationProtocol, assert_development_seed, sample_cycles_per_bit
from .solver import OJTRTASolver


def _aggregate(rows: list[dict]) -> dict[str, float]:
    return {
        "ud_total_cost": float(np.mean([row["ud_total_cost"] for row in rows])),
        "mean_task_delay_s": float(np.mean([row["mean_task_delay_s"] for row in rows])),
        "ud_cumulative_energy_j": float(sum(row["ud_total_energy_j"] for row in rows)),
        "suav_mean_energy_j": float(np.mean([row["suav_mean_energy_j"] for row in rows])),
    }


def run_paired_episode(config: OJTRTAConfig, protocol: EvaluationProtocol,
                       users: int, seed: int, suav_cpu_ghz: float,
                       project_root: str) -> dict:
    """Run both controllers on one task/mobility/fading trace.

    This function itself does not bypass the formal gate; the caller must invoke
    ``assert_formal_execution_allowed`` before formal use. Unit tests use only
    synthetic non-reserved seeds.
    """
    assert_development_seed(seed)
    if config.execution_mode == "formal":
        assert_formal_execution_allowed(config, project_root)
        # Source-confirmed cycles RNG binding and independent paired physical
        # evidence are not implemented yet. Do not let a closed source gate
        # alone release the scaffold into an acceptance experiment.
        raise ProtocolGateError("paired formal runner admission pending source-bound RNG and physical evidence")
    scenario_config = dataclasses.replace(config, suav_cpu_hz=float(suav_cpu_ghz) * 1e9)
    solver = OJTRTASolver(scenario_config)
    ocm = FrozenOCMAdapter(
        project_root,
        users=users,
        slots=protocol.horizon,
        seed=seed,
        data_min_mbit=protocol.data_min_mbit,
        data_max_mbit=protocol.data_axis_mbit,
        suav_cpu_ghz=suav_cpu_ghz,
        carrier_hz=scenario_config.channel.carrier_hz,
    )
    physical = np.random.default_rng(seed)
    fading_rng = np.random.default_rng(seed ^ 0x0A771A)
    oj_game_rng = np.random.default_rng(seed ^ 0x6D5544)
    ocm_rng = np.random.default_rng(seed ^ 0x6E372A91)
    xy, velocity, mean_velocity, user_cpu = _initial_users(scenario_config, physical, users)
    oj_state = NetworkState(
        np.asarray(scenario_config.luav_xy),
        np.asarray(scenario_config.suav_initial_xy),
        VirtualQueues(np.zeros(4), np.zeros(4)),
        0,
    )
    ocm_server_xy = np.vstack((
        np.asarray(scenario_config.luav_xy), np.asarray(scenario_config.suav_initial_xy)
    ))
    oj_rows: list[dict] = []
    ocm_rows: list[dict] = []

    for slot in range(protocol.horizon):
        task = TaskBatch(
            data_bits=protocol.sample_data_bits(physical, users),
            cycles_per_bit=sample_cycles_per_bit(physical, users, scenario_config.cycles),
            deadline_s=np.full(users, scenario_config.deadline_s),
            user_cpu_hz=user_cpu,
            user_xy=xy,
            gamma_time=np.full(users, scenario_config.gamma_time),
            gamma_energy=np.full(users, scenario_config.gamma_energy),
            tx_power_w=np.full(users, scenario_config.channel.tx_power_w),
        )
        fading_los, fading_nlos = draw_fading(5, users, scenario_config.channel, fading_rng)
        oj_snapshot = channel_snapshot_from_fading(
            task, oj_state.luav_xy, oj_state.suav_xy,
            scenario_config.luav_height_m, scenario_config.suav_height_m,
            scenario_config.luav_bandwidth_hz, scenario_config.suav_bandwidth_hz,
            scenario_config.channel, fading_los, fading_nlos,
        )
        ocm_snapshot = channel_snapshot_from_fading(
            task, ocm_server_xy[0], ocm_server_xy[1:],
            scenario_config.luav_height_m, scenario_config.suav_height_m,
            scenario_config.luav_bandwidth_hz, scenario_config.suav_bandwidth_hz,
            scenario_config.channel, fading_los, fading_nlos,
        )
        oj = solver.solve_slot(
            oj_state, task, fading_rng, oj_game_rng, channel_override=oj_snapshot
        )
        frozen = ocm.solve_slot(
            task, velocity, ocm_server_xy,
            ocm_snapshot.full_band_rates_bps, ocm_rng,
        )
        oj_rows.append({
            "slot": slot,
            "ud_total_cost": float(np.sum(
                scenario_config.gamma_time * oj.task_delay_s
                + scenario_config.gamma_energy * oj.ud_energy_j
            )),
            "mean_task_delay_s": float(np.mean(oj.task_delay_s)),
            "ud_total_energy_j": float(np.sum(oj.ud_energy_j)),
            "suav_mean_energy_j": float(np.mean(
                oj.suav_compute_energy_j + oj.suav_propulsion_energy_j
            )),
            "controller_wall_s": oj.controller_wall_s,
        })
        ocm_rows.append({
            "slot": slot,
            "ud_total_cost": frozen["cost"],
            "mean_task_delay_s": float(np.mean(frozen["delay"])),
            "ud_total_energy_j": float(np.sum(frozen["ud_energy"])),
            "suav_mean_energy_j": float(np.mean(frozen["suav_energy"])),
            "controller_wall_s": frozen["controller_wall_s"],
        })
        oj_state = oj.next_state
        ocm_server_xy = frozen["next_xy"]
        xy, velocity = _update_mobility(
            scenario_config, xy, velocity, mean_velocity, physical
        )

    oj_metrics = _aggregate(oj_rows)
    ocm_metrics = _aggregate(ocm_rows)
    return {
        "protocol": protocol.__dict__,
        "users": users,
        "seed": seed,
        "suav_cpu_ghz": suav_cpu_ghz,
        "ojtrta": {"metrics": oj_metrics, "rows": oj_rows},
        "ocm_v1": {
            "metrics": ocm_metrics,
            "rows": ocm_rows,
            "source_sha256": ocm.source_sha256,
            "observation_adapter": "hash_locked_behavior_equivalent_context_injection",
        },
        "shared_exogenous": {
            "task_mobility_fading_stream": True,
            "common_random_numbers": scenario_config.channel.common_random_numbers,
        },
    }

