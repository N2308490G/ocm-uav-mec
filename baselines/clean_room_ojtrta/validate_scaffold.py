"""CPU-only validation driver for the clean-room source scaffold."""

from __future__ import annotations

import compileall
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "clean_room_ojtrta"
LOG_DIR = PACKAGE / "test_logs"
OCM_SOURCE = ROOT / "runs/ocm_v1_fullgrid_dev_20261110_b/source/engine.py"
EXPECTED_OCM_SHA = "1c070d546999fec079ed131e3fceb2c22b6103f02604d8a2b9b3f370649e863a"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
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
    started = dt.datetime.now(dt.timezone.utc)
    compile_pass = compileall.compile_dir(PACKAGE, quiet=1)
    tests = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "clean_room_ojtrta/tests", "-v"],
        cwd=ROOT, env=environment, text=True, capture_output=True, check=False,
    )
    (LOG_DIR / "unit_tests_20261124.log").write_text(
        tests.stdout + tests.stderr, encoding="utf-8"
    )
    match = re.search(r"Ran (\d+) tests", tests.stdout + tests.stderr)
    test_count = int(match.group(1)) if match else None

    validator = ROOT / "diagnostics/ocm_core_20261124/validate_ojtrta_protocol_gate.py"
    gate = subprocess.run(
        [sys.executable, str(validator)], cwd=ROOT, env=environment,
        text=True, capture_output=True, check=False,
    )
    (LOG_DIR / "protocol_gate_20261124.log").write_text(
        gate.stdout + gate.stderr, encoding="utf-8"
    )
    status = json.loads((ROOT / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate_status.json").read_text())
    expected_gate_rc = 0 if status["gate_closed"] else 2

    forbidden = re.compile(r"^\s*(?:from|import)\s+(torch|tensorflow|cupy|jax|numba)\b", re.MULTILINE)
    forbidden_hits: list[str] = []
    for path in PACKAGE.rglob("*.py"):
        if forbidden.search(path.read_text(encoding="utf-8")):
            forbidden_hits.append(str(path.relative_to(ROOT)))

    ocm_actual = sha256(OCM_SOURCE)
    formal_template = PACKAGE / "configs/ojtrta_formal_confirmed.template.json"
    template = json.loads(formal_template.read_text(encoding="utf-8"))
    template_seeds = template["initialization"]["seeds"]
    final_seed_absent = not any(86111001 <= int(seed) <= 86111032 for seed in template_seeds)

    passed = bool(
        compile_pass
        and tests.returncode == 0
        and gate.returncode == expected_gate_rc
        and not forbidden_hits
        and ocm_actual == EXPECTED_OCM_SHA
        and final_seed_absent
    )
    summary = {
        "status": "PASS" if passed else "FAIL",
        "started_utc": started.isoformat(),
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "compileall_pass": compile_pass,
        "unit_test_returncode": tests.returncode,
        "unit_test_count": test_count,
        "protocol_gate_returncode": gate.returncode,
        "expected_protocol_gate_returncode": expected_gate_rc,
        "gate_closed": status["gate_closed"],
        "formal_execution_attempted": False,
        "author_or_third_party_optimizer_executed": False,
        "frozen_ocm_adapter_synthetic_unit_test_executed": True,
        "forbidden_accelerator_imports": forbidden_hits,
        "ocm_v1_source_sha256": ocm_actual,
        "ocm_v1_source_unchanged": ocm_actual == EXPECTED_OCM_SHA,
        "final_holdout_seed_in_formal_template": not final_seed_absent,
        "environment": {
            key: environment[key] for key in (
                "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES", "JAX_PLATFORMS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            )
        },
        "logs": {
            "unit_tests": "clean_room_ojtrta/test_logs/unit_tests_20261124.log",
            "protocol_gate": "clean_room_ojtrta/test_logs/protocol_gate_20261124.log",
        },
    }
    path = LOG_DIR / "validation_summary_20261124.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

