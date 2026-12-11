"""Fail-closed provenance for future paired result reuse. No solver execution."""
from __future__ import annotations
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()

def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_binding(root, config_path):
    root = Path(root)
    paths = sorted((root / "clean_room_ojtrta").glob("*.py"))
    paths += [
        root / "runs/ocm_v1_fullgrid_dev_20261110_b/source/engine.py",
        root / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate.json",
        root / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate_status.json",
        root / "diagnostics/ocm_core_20261124/validate_ojtrta_protocol_gate.py",
        root / "acceptance_contract.json",
        root / "protocol.json",
        root / "papers/supp1-3581531.pdf",
    ]
    return {
        "files": {str(p.relative_to(root)): file_digest(p) for p in paths},
        "config_sha256": file_digest(config_path),
        "environment": {"python": platform.python_version(),
                        "numpy": version("numpy"), "scipy": version("scipy")},
    }

def job_binding(manifest, protocol, scenario, seed):
    return {"manifest_sha256": digest(manifest), "protocol": protocol,
            "scenario": scenario, "seed": seed}

def seal_result(result, binding):
    if "_provenance" in result:
        raise ValueError("result already sealed")
    return {**result, "_provenance": {
        "schema": 1, "binding": binding, "payload_sha256": digest(result)
    }}

def verify_result(result, binding):
    proof = result.get("_provenance")
    if not isinstance(proof, dict) or proof.get("schema") != 1:
        raise ValueError("missing or unsupported result provenance")
    if proof.get("binding") != binding:
        raise ValueError("result source/config/protocol/job fingerprint mismatch")
    payload = {k:v for k,v in result.items() if k != "_provenance"}
    if proof.get("payload_sha256") != digest(payload):
        raise ValueError("result payload digest mismatch")
    for key in ("seed", "protocol", "scenario"):
        if payload.get(key) != binding[key]:
            raise ValueError("result identity mismatch: " + key)
    return result

def verify_manifest(existing, expected):
    if digest(existing) != digest(expected):
        raise ValueError("existing manifest differs; preserve it and choose a new output path")
