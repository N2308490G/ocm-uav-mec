"""One-time transactional closure of the OJTRTA protocol gate.

This command does not execute OJTRTA, OCM-v1, author code, or any 60-cell
evaluation.  It validates an operator-completed formal configuration against
the official supplement, runs the clean-room unit tests, updates the five
remaining machine fields, and requires the existing validator to return zero.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import OJTRTAConfig, load_config, sha256


FIELD_BY_CONFIG = {
    "cycles_per_bit_sampling_law_and_random_seeds": "cycles",
    "carrier_pathloss_small_scale_fading_and_realization_order": "channel",
    "propulsion_constants_and_slot_duration": "propulsion",
    "suav_energy_constraint_semantics": "energy",
    "initial_user_uav_positions_mobility_and_random_seeds": "initialization",
}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _run_tests(root: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment.update({
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "HIP_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    return subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "clean_room_ojtrta/tests", "-v"],
        cwd=root, env=environment, text=True, capture_output=True, check=False,
    )


def _provenance_check(config: OJTRTAConfig, supplement: Path) -> str:
    config.assert_publication_provenance()
    supplement_digest = sha256(supplement)
    for name, provenance in (
        ("cycles", config.cycles.provenance),
        ("channel", config.channel.provenance),
        ("propulsion", config.propulsion.provenance),
        ("energy", config.energy.provenance),
        ("initialization", config.initialization.provenance),
    ):
        if Path(provenance.source_file).name != supplement.name:
            raise ValueError(f"{name} provenance does not name {supplement.name}")
        if provenance.evidence_sha256 != supplement_digest:
            raise ValueError(f"{name} provenance hash does not match the official supplement")
    return supplement_digest


def _closed_payload(config: OJTRTAConfig, key: str) -> dict[str, Any]:
    value = dataclasses.asdict(getattr(config, key))
    value["status"] = "closed_source"
    value["closed_by"] = "official_supplement_and_strong_config_validation"
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--supplement", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--receipt", default="diagnostics/ocm_core_20261124/protocol_gate_closure_receipt.json")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    supplement = Path(args.supplement).resolve()
    config_path = Path(args.config).resolve()
    if not supplement.is_file():
        raise FileNotFoundError(supplement)
    config = load_config(config_path)
    if config.execution_mode != "formal":
        raise ValueError("the completed configuration must use execution_mode=formal")
    supplement_digest = _provenance_check(config, supplement)

    tests = _run_tests(root)
    if tests.returncode != 0:
        raise RuntimeError("clean-room unit tests failed; gate was not modified\n" + tests.stdout + tests.stderr)

    gate_path = root / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate.json"
    validator = root / "diagnostics/ocm_core_20261124/validate_ojtrta_protocol_gate.py"
    original_bytes = gate_path.read_bytes()
    original_digest = hashlib.sha256(original_bytes).hexdigest()
    gate = json.loads(original_bytes)
    if gate["current_gate"]["closed"]:
        raise RuntimeError("protocol gate is already closed; refusing a second closure")

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = gate_path.parent / "gate_backups" / f"{timestamp}_{original_digest}.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(original_bytes)

    relative_supplement = supplement.relative_to(root)
    gate["revision"] = "official_supplement_closed_" + timestamp
    gate["reference"].update({
        "ieee_supplement_obtained": True,
        "supplement_path": str(relative_supplement),
        "supplement_sha256": supplement_digest,
    })
    for field in gate["mandatory_fields"]:
        name = field["field"]
        if name not in FIELD_BY_CONFIG:
            continue
        key = FIELD_BY_CONFIG[name]
        preserved = {
            k: v for k, v in field.items()
            if k in {"field", "protocol_a", "protocol_b", "known", "closed"}
        }
        field.clear()
        field.update(preserved)
        field.update(_closed_payload(config, key))
        field["field"] = name
    gate["current_gate"]["closed"] = True
    gate["current_gate"]["paper_equivalent_execution_allowed"] = True
    gate["current_gate"]["paper_eligible_cells"] = None
    gate["current_gate"]["confirmed_wins"] = None

    _atomic_json(gate_path, gate)
    validation = subprocess.run(
        [sys.executable, str(validator)], cwd=root,
        text=True, capture_output=True, check=False,
    )
    if validation.returncode != 0:
        gate_path.write_bytes(original_bytes)
        subprocess.run([sys.executable, str(validator)], cwd=root, check=False)
        raise RuntimeError(
            "candidate protocol closure failed the machine validator; original gate restored\n"
            + validation.stdout + validation.stderr
        )

    status_path = root / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if not status.get("gate_closed") or not status.get("paper_equivalent_execution_allowed"):
        gate_path.write_bytes(original_bytes)
        subprocess.run([sys.executable, str(validator)], cwd=root, check=False)
        raise RuntimeError("validator returned zero without a closed gate; original gate restored")

    receipt = {
        "closed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "supplement": str(relative_supplement),
        "supplement_sha256": supplement_digest,
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "previous_gate_sha256": original_digest,
        "closed_gate_sha256": sha256(gate_path),
        "gate_status_sha256": sha256(status_path),
        "backup": str(backup.relative_to(root)),
        "unit_tests_returncode": tests.returncode,
        "unit_tests_stdout": tests.stdout,
        "unit_tests_stderr": tests.stderr,
        "validator_returncode": validation.returncode,
        "formal_experiment_started": False,
        "author_or_third_party_optimizer_executed": False,
    }
    receipt_path = root / args.receipt
    _atomic_json(receipt_path, receipt)
    print(json.dumps({
        "gate_closed": True,
        "receipt": str(receipt_path),
        "receipt_sha256": sha256(receipt_path),
        "formal_experiment_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

