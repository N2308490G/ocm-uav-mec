"""Gate-protected formal manifest and clean-room OJTRTA runner.

This entry point cannot run while the protocol gate is false.  It never imports
or executes author/third-party optimizer code.  The final reserved holdout is
also blocked unless an explicit hash-bound release file is supplied.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .config import (
    FINAL_SEED_FIRST,
    FINAL_SEED_LAST,
    assert_formal_execution_allowed,
    load_config,
    sha256,
)
from .frozen_ocm_adapter import EXPECTED_OCM_SHA256
from .paired_evaluation import run_paired_episode
from .protocols import protocol_a, protocol_b, scenario_grid
from .result_provenance import source_binding, job_binding, seal_result, verify_result, verify_manifest


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def build_manifest(config_path: Path, seeds: tuple[int, ...], phase: str) -> dict:
    protocols = [protocol_a().__dict__, protocol_b().__dict__]
    cells = []
    for protocol in protocols:
        for scenario in scenario_grid():
            for metric in (
                "ud_total_cost", "mean_task_delay_s",
                "ud_cumulative_energy_j", "suav_mean_energy_j",
            ):
                cells.append({"protocol": protocol["name"], "scenario": scenario, "metric": metric})
    return {
        "phase": phase,
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "protocols": protocols,
        "scenarios": scenario_grid(),
        "metric_cells_per_protocol": 60,
        "seeds": list(seeds),
        "cells": cells,
        "controllers": {
            "proposed": {
                "name": "OCM-v1",
                "source_sha256": EXPECTED_OCM_SHA256,
                "source_locked": True,
                "observation_adapter": "hash-locked behavior-equivalent shared-rate context",
            },
            "reference": {
                "name": "clean-room OJTRTA",
                "author_or_third_party_code": False,
            },
        },
        "same_exogenous_per_pair": [
            "task sizes", "cycles per bit", "UD CPU", "UD mobility",
            "LoS/NLoS fading realization", "task deadline",
        ],
        "lower_is_better": True,
        "missing_or_tied_is_win": False,
        "minimum_strict_wins": 55,
        "author_or_third_party_optimizer_executed": False,
    }


def _validate_holdout_release(root: Path, release_path: Path, config_path: Path) -> tuple[int, ...]:
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if release.get("decision") != "RELEASE_FINAL_HOLDOUT_ONCE":
        raise RuntimeError("final holdout release decision is absent")
    if release.get("config_sha256") != sha256(config_path):
        raise RuntimeError("final holdout release is not bound to this config")
    gate_status = root / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate_status.json"
    if release.get("gate_status_sha256") != sha256(gate_status):
        raise RuntimeError("final holdout release is not bound to the current closed gate")
    seeds = tuple(range(FINAL_SEED_FIRST, FINAL_SEED_LAST + 1))
    if release.get("seeds") != list(seeds):
        raise RuntimeError("final holdout release seed set is invalid")
    return seeds


def _assert_execution_ready() -> None:
    # Also blocks cached-result-only execution while engineering gates remain open.
    raise RuntimeError('formal execution remains blocked pending source-bound RNG and physical evidence')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", choices=("alignment", "frozen_holdout"), default="alignment")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--holdout-release")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    assert_formal_execution_allowed(config, root)
    if args.execute:
        _assert_execution_ready()
    if args.phase == "alignment":
        seeds = config.initialization.seeds
    else:
        if not args.holdout_release:
            raise RuntimeError("--holdout-release is required for frozen_holdout")
        seeds = _validate_holdout_release(root, Path(args.holdout_release).resolve(), config_path)
    manifest = build_manifest(config_path, seeds, args.phase)
    manifest['source_binding'] = source_binding(root, config_path)
    manifest_path = Path(args.manifest).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        verify_manifest(json.loads(manifest_path.read_text(encoding='utf-8')), manifest)
    else:
        _atomic_json(manifest_path, manifest)
    print(json.dumps({"manifest": str(manifest_path), "sha256": sha256(manifest_path),
                      "execute": args.execute, "jobs": 2 * 15 * len(seeds)}, indent=2))
    if not args.execute:
        return 0

    output_root = manifest_path.parent / (manifest_path.stem + "_paired_results")
    output_root.mkdir(parents=True, exist_ok=True)
    completed: list[dict] = []
    for protocol_factory in (protocol_a, protocol_b):
        for scenario in scenario_grid():
            protocol = protocol_factory(float(scenario["data_axis_mbit"]))
            for seed in seeds:
                job_name = f"{protocol.name}_{scenario['axis']}_{scenario['value']}_seed{seed}"
                result_path = output_root / f"{job_name}.result.json"
                binding = job_binding(manifest, protocol.__dict__, scenario, int(seed))
                if result_path.exists():
                    result = verify_result(json.loads(result_path.read_text(encoding="utf-8")), binding)
                else:
                    result = run_paired_episode(
                        config, protocol, int(scenario["users"]), int(seed),
                        float(scenario["suav_cpu_ghz"]), str(root),
                    )
                    result["scenario"] = scenario
                    result = seal_result(result, binding)
                    verify_result(result, binding)
                    _atomic_json(result_path, result)
                completed.append(result)
    summaries = []
    wins_by_protocol: dict[str, int] = {}
    for protocol_name in sorted({row["protocol"]["name"] for row in completed}):
        wins = 0
        protocol_rows = [row for row in completed if row["protocol"]["name"] == protocol_name]
        for scenario in scenario_grid():
            group = [
                row for row in protocol_rows
                if row["scenario"]["axis"] == scenario["axis"]
                and row["scenario"]["value"] == scenario["value"]
            ]
            if not group:
                raise RuntimeError(f"missing paired results for {protocol_name} {scenario}")
            for metric in (
                "ud_total_cost", "mean_task_delay_s",
                "ud_cumulative_energy_j", "suav_mean_energy_j",
            ):
                ocm_mean = sum(row["ocm_v1"]["metrics"][metric] for row in group) / len(group)
                ojtrta_mean = sum(row["ojtrta"]["metrics"][metric] for row in group) / len(group)
                strict_win = ocm_mean < ojtrta_mean
                wins += int(strict_win)
                summaries.append({
                    "protocol": protocol_name,
                    "scenario": scenario,
                    "metric": metric,
                    "ocm_v1_mean": ocm_mean,
                    "clean_room_ojtrta_mean": ojtrta_mean,
                    "strict_ocm_win": strict_win,
                    "seeds": list(seeds),
                })
        wins_by_protocol[protocol_name] = wins
    summary_path = output_root / "paired_60cell_summary.json"
    _atomic_json(summary_path, {
        "phase": args.phase,
        "wins_by_protocol": wins_by_protocol,
        "minimum_required_strict_wins": 55,
        "missing_or_tied_is_win": False,
        "cells": summaries,
        "sota_claim": False,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

