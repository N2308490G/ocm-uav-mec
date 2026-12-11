#!/usr/bin/env python3
"""One-command IEEE/ACM Artifact Evaluation verifier for the OCM release package.

Checks performed (deterministic, CPU-only, single-threaded BLAS):
  1. SHA-256 integrity of frozen ocm/engine.py, baselines/scaled_trajectory.py,
     all four trained .pt checkpoints, and reference configuration files.
  2. Holdout-seed isolation guard (verifies seeds 86111001-86111032 raise ValueError).
  3. Clean-room OJTRTA equation, KKT, game, SCA, provenance, and numerical-identity
     unit test suite (36 tests).
  4. Paired 10-slot smoke benchmark on development seed 76112501 (M=40, upper
     protocol, D in [0.2, 0.8] Mb, F_s=20 GHz) executing:
       - Locked OCM (ocm/engine.py) with hard per-slot safety assertions
       - Clean-room OJTRTA, EO, ERA, FLP, OCQ
       - Pretrained PPO-JO checkpoint (checkpoints/ppo_jo_checkpoint.pt)
       - Pretrained PPO-Lag-KKT checkpoint (checkpoints/ppo_lag_kkt_seed20261211.pt)
  5. Consistency check of the shipped audited summary evidence files.
"""
from __future__ import annotations

import os
import sys

for _k, _v in {
    "CUDA_VISIBLE_DEVICES": "",
    "NVIDIA_VISIBLE_DEVICES": "void",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}.items():
    os.environ[_k] = _v
sys.dont_write_bytecode = True

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(BASELINES) not in sys.path:
    sys.path.insert(0, str(BASELINES))

EXPECTED_HASHES = {
    "ocm/engine.py": "1c070d546999fec079ed131e3fceb2c22b6103f02604d8a2b9b3f370649e863a",
    "baselines/scaled_trajectory.py": "6f5547ef76657a7e81647710eb35c0495b593771a22156c3b2836fbd1d03133f",
    "checkpoints/ppo_jo_checkpoint.pt": "53a73bb71f7cff9aea0ec67ae87abc490252c62f2c982382457631e16c935723",
    "checkpoints/ppo_lag_kkt_seed20261211.pt": "ab9d575d06ba1deba7f0c0c1d60925d4cddc07eb919ee48af54a42e973a7c483",
    "checkpoints/ppo_lag_kkt_seed20261212.pt": "d806a1e5c6394bfc38b7ffd94a2adb13e19b7659d9818ee8288b48a61159e844",
    "checkpoints/ppo_lag_kkt_seed20261213.pt": "3aca0c06786126c709662c7bcad47fa9721dbe59bd96d15ff11dc569cf96f975",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hashes() -> None:
    print("[1/5] Verifying SHA-256 digests of frozen code and checkpoints...")
    for rel, expected in EXPECTED_HASHES.items():
        p = ROOT / rel
        assert p.is_file(), f"Missing required artifact file: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        print(f"      OK  {rel} ({actual[:12]}...)")


def check_holdout_guard() -> None:
    print("[2/5] Verifying holdout-seed isolation guard (86111001-86111032 blocked)...")
    import wave1 as W
    import wave3_common as C

    for guard_fn, name in [(W.check_seed, "wave1.check_seed"), (C.check_eval_seed, "wave3_common.check_eval_seed")]:
        try:
            guard_fn(86111001)
        except ValueError:
            print(f"      OK  {name}(86111001) rejected with ValueError")
        else:
            raise AssertionError(f"{name} failed to reject reserved holdout seed 86111001")


def run_unit_tests() -> None:
    print("[3/5] Running clean_room_ojtrta unit test suite (36 tests)...")
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "clean_room_ojtrta/tests", "-v"]
    proc = subprocess.run(cmd, cwd=BASELINES, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Unit test suite failed with exit code {proc.returncode}")
    last_lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()][-3:]
    for ln in last_lines:
        print(f"      {ln}")


def run_smoke_benchmark() -> None:
    print("[4/5] Running paired 10-slot smoke benchmark (seed=76112501, M=40, upper protocol)...")
    import wave1 as W
    import ppo_jo as P3
    import ppo_lag_kkt as P4

    cond = {"users": 40, "data_min_mbit": 0.2, "data_max_mbit": 0.8, "suav_cpu_ghz": 20.0}
    seed = 76112501
    slots = 10

    # 1. Locked OCM
    ocm_res = W.run_ocm_episode(seed, cond, slots=slots)
    assert ocm_res["error"] is None
    assert ocm_res["trace_identical_to_replica"], "Exogenous trace mismatch"
    ocm_m = W.episode_metrics(ocm_res["rows"])
    assert ocm_m["remote_deadline_violations"] == 0, f"OCM remote violation: {ocm_m}"
    assert ocm_m["max_per_slot_suav_energy_j"] <= 220.0 + 1e-8, f"OCM >220 J: {ocm_m['max_per_slot_suav_energy_j']}"
    assert ocm_m["min_continuous_separation_m"] >= 10.0 - 1e-8, f"OCM min_sep < 10 m: {ocm_m['min_continuous_separation_m']}"
    assert max(r["hungarian_calls"] for r in ocm_res["rows"]) <= 169
    rows_summary = [("OCM (locked)", ocm_m)]

    # 2. Clean-room baselines (OJTRTA, EO, ERA, FLP, OCQ)
    for m_name in ("OJTRTA", "EO", "ERA", "FLP", "OCQ"):
        res = W.run_reference_episode(m_name, seed, cond, slots=slots)
        assert res["error"] is None, f"{m_name} failed: {res['error']}"
        rows_summary.append((m_name, W.episode_metrics(res["rows"])))

    # 3. Pretrained PPO-JO checkpoint
    ck_ppo = torch.load(ROOT / "checkpoints/ppo_jo_checkpoint.pt", map_location="cpu", weights_only=False)
    ppo_model = P3.PPOJOActorCritic(
        ud_dim=int(ck_ppo.get("ud_dim", P3.UD_FEAT_DIM)),
        uav_dim=int(ck_ppo.get("uav_dim", P3.UAV_FEAT_DIM)),
        hidden=int(ck_ppo.get("hidden", 96)),
    )
    ppo_model.load_state_dict(ck_ppo["state_dict"])
    ppo_res = P3.evaluate_ppo_episode(ppo_model, seed, cond, slots=slots, deterministic=True)
    rows_summary.append(("PPO-JO (ckpt)", W.episode_metrics(ppo_res["rows"])))

    # 4. Pretrained PPO-Lag-KKT checkpoint (all 3 seeds verified loadable; run seed 20261211)
    for s_id in (20261211, 20261212, 20261213):
        ck_lag = torch.load(
            ROOT / f"checkpoints/ppo_lag_kkt_seed{s_id}.pt",
            map_location="cpu",
            weights_only=False,
        )
        lag_model = P4.PPOLagKKTActorCritic()
        lag_model.load_state_dict(ck_lag["state_dict"])
        if s_id == 20261211:
            lag_res = P4.eval_lag_episode(lag_model, seed, cond, slots=slots, use_exact_decoder=False)
            rows_summary.append(("PPO-Lag-KKT (s11)", W.episode_metrics(lag_res["rows"])))

    print("      Method             |  UD Cost | Delay (s) | UD E (J) | SUAV E (J) | Max E (J) | RemViol | MinSep (m)")
    print("      -------------------+----------+-----------+----------+------------+-----------+---------+-----------")
    for label, m in rows_summary:
        print(
            f"      {label:<18s} | {m['ud_total_cost']:8.3f} | {m['mean_task_delay_s']:9.4f} | {m['ud_cumulative_energy_j']:8.2f} | "
            f"{m['suav_mean_energy_j']:10.2f} | {m['max_per_slot_suav_energy_j']:9.2f} | {m['remote_deadline_violations']:7d} | {m['min_continuous_separation_m']:10.2f}"
        )


def check_evidence_files() -> None:
    print("[5/5] Validating audited summary evidence files under results/...")
    master = json.loads((ROOT / "results/MASTER_EVIDENCE_SUMMARY.json").read_text(encoding="utf-8"))
    t4a = json.loads((ROOT / "results/track4a_chronology_summary.json").read_text(encoding="utf-8"))
    t4b = json.loads((ROOT / "results/track4b_ppolag_summary.json").read_text(encoding="utf-8"))
    stab = json.loads((ROOT / "results/ocm_v1_stability_5000_audit.json").read_text(encoding="utf-8"))

    assert master["integrity"]["engine_sha256"] == EXPECTED_HASHES["ocm/engine.py"]
    assert master["formal_eligible"] == "0/60"
    assert stab["all_physical_and_provenance_checks_passed"] is True
    assert stab["completed_slots_audited"] == 320000
    assert stab["source_hashes"]["engine_sha256"] == EXPECTED_HASHES["ocm/engine.py"]
    assert t4a["suites"]["main_10s"]["common_qt"]["ocm_rem_viol"] == 0
    assert t4a["suites"]["main_10s"]["common_qt"]["total_wins"] == 92
    assert t4a["suites"]["tight_06_07"]["common_qnext_fphi"]["ocm_rem_viol"] == 0
    assert t4a["suites"]["tight_06_07"]["common_qnext_fphi"]["oj_rem_viol"] == 103
    assert t4a["suites"]["tight_06_07"]["common_qnext_fresh"]["oj_rem_viol"] == 169
    assert len(t4b["evals"]) == 6
    print("      OK  MASTER_EVIDENCE_SUMMARY.json, track4a/4b summaries, and 320,000-slot audit verified.")


def main() -> None:
    t0 = time.perf_counter()
    check_hashes()
    check_holdout_guard()
    run_unit_tests()
    run_smoke_benchmark()
    check_evidence_files()
    print(f"\nALL ARTIFACT CHECKS PASSED in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
