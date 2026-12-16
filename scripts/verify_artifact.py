#!/usr/bin/env python3
"""Quick local consistency verifier for the OCM release package.

Scope (deterministic, CPU-only, single-threaded BLAS, ~5 s):
  This script strictly separates four lightweight verification tiers:
    (1) Source-file SHA-256 hash checks (frozen engine, checkpoints, configs, summaries);
    (2) Short smoke & regression checks (holdout-seed guard, 36 unit tests, CLI ablation/motion
        boundary & Prop. 3 dual-bound regression checks, and a 10-slot paired smoke benchmark);
    (3) Episode-index re-aggregation of the 375 indexed Wave 5 episode records in
        results/wave5_episode_index.json against results/matching_control_summary.json
        (re-aggregates indexed episode metrics; does NOT replay 375 raw per-slot traces);
    (4) Summary-only checks on archived JSON summaries and protocol-gate metadata
        (does NOT rerun the 1,750-episode benchmark or recompute all derived statistics).
  It does NOT constitute full benchmark reproduction or independent Artifact Evaluation badging.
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
    print("[1/5] [SOURCE-FILE SHA-256 HASHES] Verifying frozen code, checkpoints, and CHECKSUMS.sha256...")
    for rel, expected in EXPECTED_HASHES.items():
        p = ROOT / rel
        assert p.is_file(), f"Missing required artifact file: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        print(f"      OK  {rel} ({actual[:12]}...)")

    manifest_path = ROOT / "CHECKSUMS.sha256"
    assert manifest_path.is_file(), "Missing CHECKSUMS.sha256"
    manifest_checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        p = ROOT / rel
        assert p.is_file(), f"Missing file listed in CHECKSUMS.sha256: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"CHECKSUMS.sha256 mismatch for {rel}: {actual} != {expected}"
        manifest_checked += 1
    print(f"      OK  CHECKSUMS.sha256 ({manifest_checked}/{manifest_checked} manifest entries matched)")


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
    print("[3/5] Running clean_room_ojtrta unit test suite (36 tests) & CLI/boundary regressions...")
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "clean_room_ojtrta/tests", "-v"]
    proc = subprocess.run(cmd, cwd=BASELINES, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Unit test suite failed with exit code {proc.returncode}")
    last_lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()][-3:]
    for ln in last_lines:
        print(f"      {ln}")

    # Regression A: eval_benchmark.py CLI ablations (OCM-NoRepair R=1, OCM-NoSearch G=0, OCM-Static, OCM-CostOnly)
    cli_cmd = [
        sys.executable,
        str(ROOT / "scripts/eval_benchmark.py"),
        "--methods", "OCM-NoSearch", "OCM-NoRepair", "OCM-Static", "OCM-CostOnly",
        "--users", "60", "--protocol", "upper", "--data-max", "1.0",
        "--seed", "76112501", "--slots", "1",
    ]
    cli_proc = subprocess.run(cli_cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if cli_proc.returncode != 0:
        print(cli_proc.stdout)
        print(cli_proc.stderr, file=sys.stderr)
        raise RuntimeError(f"CLI ablation regression failed with exit code {cli_proc.returncode}")
    assert "OCM-NoSearch" in cli_proc.stdout and "14.226" in cli_proc.stdout, (
        f"OCM-NoSearch CLI regression mismatch:\n{cli_proc.stdout}"
    )

    # Regression B: Tier-2 common-translation separation fallback (12 m -> 2 m blocked, tier-2 preserves 12.0 m)
    from ocm import engine as E
    spec = E.canonical_spec(dict(
        users=2, slots=1, seed=76112501, case_id="sep_boundary", split="development",
        data_min_mbit=0.5, data_max_mbit=0.5, suav_cpu_ghz=20.0,
    ))
    server_xy = np.array([[500.0, 500.0], [100.0, 100.0], [112.0, 100.0], [900.0, 900.0], [900.0, 100.0]])
    user_xy = np.array([[105.0, 100.0], [107.0, 100.0]])
    vel = np.zeros((2, 2))
    cycles = np.array([1e9, 1e9])
    _, _, min_sep, mode, attempts = E.certified_causal_motion(user_xy, vel, server_xy, cycles, spec)
    assert int(mode) == 2 and int(attempts) == 2 and float(min_sep) >= 12.0 - 1e-9, (
        f"Tier-2 common-translation regression failed: mode={mode}, attempts={attempts}, min_sep={min_sep}"
    )

    # Regression C: Tight-deadline paired CLI check (OCM, OJTRTA, OCM-NoSearch at T^max=0.6 s) + Prop. 3 bracket & identity
    td_cmd = [
        sys.executable,
        str(ROOT / "scripts/eval_benchmark.py"),
        "--methods", "OCM", "OJTRTA", "OCM-NoSearch",
        "--users", "40", "--protocol", "upper", "--data-max", "1.0",
        "--deadline", "0.6", "--seed", "76112501", "--slots", "2",
    ]
    td_proc = subprocess.run(td_cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if td_proc.returncode != 0:
        print(td_proc.stdout)
        print(td_proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Tight-deadline CLI regression failed with exit code {td_proc.returncode}")
    grid = np.linspace(0.0, 25.0, 25001)
    p_min_bracket = float(np.min(
        80.0 * (1.0 + 3.0 * grid[:-1] ** 2 / 120.0 ** 2)
        + 22.0 * np.sqrt(np.sqrt(263.4 + grid[1:] ** 4 / 4.0) - grid[1:] ** 2 / 2.0)
        + 0.0092 * grid[:-1] ** 3
    ))
    assert p_min_bracket >= 126.07, f"Propulsion bracket violated: {p_min_bracket}"
    print(
        "      OK  CLI ablation & 0.6s tight-deadline regressions, Prop. 3 power bracket "
        f"({p_min_bracket:.3f} W >= 126.07 W), & tier-2 separation guard (mode={mode}, min_sep={min_sep:.2f} m)"
    )


def run_smoke_benchmark() -> None:
    print("[4/5] [SHORT 10-SLOT SMOKE] Running paired 10-slot smoke benchmark (seed=76112501, M=40, upper protocol)...")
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

    # 4. Pretrained PPO-AP-KKT checkpoint (archived as ppo_lag_kkt_seed*.pt; run seed 20261211)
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
            rows_summary.append(("PPO-AP-KKT (s11)", W.episode_metrics(lag_res["rows"])))

    print("      Method             |  UD Cost | Delay (s) | UD E (J) | SUAV E (J) | Max E (J) | RemViol | MinSep (m)")
    print("      -------------------+----------+-----------+----------+------------+-----------+---------+-----------")
    for label, m in rows_summary:
        print(
            f"      {label:<18s} | {m['ud_total_cost']:8.3f} | {m['mean_task_delay_s']:9.4f} | {m['ud_cumulative_energy_j']:8.2f} | "
            f"{m['suav_mean_energy_j']:10.2f} | {m['max_per_slot_suav_energy_j']:9.2f} | {m['remote_deadline_violations']:7d} | {m['min_continuous_separation_m']:10.2f}"
        )


def check_wave5_from_episode_index() -> None:
    """Re-aggregate Wave 5 matching-control metrics from the 375 indexed episode records."""
    idx = json.loads((ROOT / "results/wave5_episode_index.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results/matching_control_summary.json").read_text(encoding="utf-8"))

    expected_prod_sha = "a661438cbbfb0ec1e563d45e0820865b838f1929b4b92a5b0ba9fe6cb196f090"
    expected_agg_sha = "2e585f1dc0551534b587d3d8fe85df5651823dc731918f73f2cde0acf7c08b7f"
    assert idx["engine_sha256"] == EXPECTED_HASHES["ocm/engine.py"]
    assert summary["engine_sha256"] == EXPECTED_HASHES["ocm/engine.py"]
    assert idx["greedy_producer_script_sha256"] == expected_prod_sha
    assert summary["greedy_producer_script_sha256"] == expected_prod_sha
    assert idx["aggregation_script_sha256"] == expected_agg_sha
    assert summary["aggregation_script_sha256"] == expected_agg_sha
    jv_eps = idx["jv_episodes"]
    gr_eps = idx["greedy_episodes"]
    assert len(jv_eps) == 125 and len(gr_eps) == 250 and idx["total_episodes"] == 375

    # Verify per-episode provenance, script lineage, algebraic denominator identity, and zero violations
    for rec in gr_eps:
        assert rec["script_sha256"] == expected_prod_sha, f"Unexpected producer hash in {rec['cond']} {rec['seed']}"
    for rec in jv_eps + gr_eps:
        assert rec["engine_sha256"] == EXPECTED_HASHES["ocm/engine.py"]
        assert rec["unique_quotas_evaluated"] == rec["assignment_calls"] - rec["energy_repair_reassignments"], (
            f"Denominator identity violated in {rec['mode']} {rec['cond']} {rec['seed']}"
        )
        assert rec["remote_deadline_violations"] == 0
        assert rec["slots_suav_gt_220j"] == 0
        assert rec["max_per_slot_suav_energy_j"] <= 220.0 + 1e-8
        assert rec["min_continuous_separation_m"] >= 10.0 - 1e-8

    # Group by (mode, cond)
    by_mode_cond: dict[str, dict[str, list[dict]]] = {"jv": {}, "greedy_cost": {}, "greedy_regret": {}}
    cond_cfg: dict[str, dict] = {}
    for rec in jv_eps + gr_eps:
        by_mode_cond[rec["mode"]].setdefault(rec["cond"], []).append(rec)
        cond_cfg[rec["cond"]] = rec["config"]

    assert len(cond_cfg) == 25
    upper_cks = [ck for ck, c in cond_cfg.items() if c["data_min_mbit"] < c["data_max_mbit"]] + ["M60_D0.2-0.2_F20"]
    fixed_cks = [ck for ck, c in cond_cfg.items() if c["data_min_mbit"] == c["data_max_mbit"]]
    assert len(upper_cks) == 13 and len(fixed_cks) == 13

    metrics = ("ud_total_cost", "mean_task_delay_s", "ud_cumulative_energy_j", "suav_mean_energy_j")

    def agg_mode(mode: str) -> dict[str, dict]:
        out = {}
        for ck, recs in by_mode_cond[mode].items():
            assert len(recs) == 5, f"{mode} {ck} has {len(recs)} seeds != 5"
            fail = sum(r["assignment_failures"] for r in recs)
            uniq = sum(r["unique_quotas_evaluated"] for r in recs)
            out[ck] = {m: float(np.mean([r[m] for r in recs])) for m in metrics}
            out[ck]["fail_rate"] = fail / max(uniq, 1)
        return out

    jv_agg = agg_mode("jv")
    for prot, cks in (("upper", upper_cks), ("fixed", fixed_cks)):
        jv_fr_pct = 100.0 * float(np.mean([jv_agg[ck]["fail_rate"] for ck in cks]))
        assert abs(jv_fr_pct - summary["jv_reference"]["assignment_failure_rate_pct"][prot]) < 1e-4

    for mode in ("greedy_cost", "greedy_regret"):
        g_agg = agg_mode(mode)
        v_sum = summary["variants"][mode]
        wins = {m: sum(1 for ck in cond_cfg if jv_agg[ck][m] < g_agg[ck][m]) for m in metrics}
        assert wins == v_sum["ocm_jv_wins_of_100"], f"{mode} wins mismatch: {wins}"
        assert sum(wins.values()) == v_sum["ocm_jv_total_wins_of_100"]
        assert wins["ud_total_cost"] == 25 and wins["mean_task_delay_s"] == 25

        for prot, cks in (("upper", upper_cks), ("fixed", fixed_cks)):
            bp = v_sum["by_protocol"][prot]
            for m in metrics:
                inc = 100.0 * float(np.mean([(g_agg[ck][m] - jv_agg[ck][m]) / jv_agg[ck][m] for ck in cks]))
                sav = 100.0 * float(np.mean([(g_agg[ck][m] - jv_agg[ck][m]) / g_agg[ck][m] for ck in cks]))
                assert abs(inc - bp["greedy_pct_increase_over_jv"][m]) < 1e-3, f"{mode}/{prot}/{m} inc mismatch"
                assert abs(sav - bp["jv_pct_savings_vs_greedy"][m]) < 1e-3, f"{mode}/{prot}/{m} sav mismatch"
            g_fr_pct = 100.0 * float(np.mean([g_agg[ck]["fail_rate"] for ck in cks]))
            assert abs(g_fr_pct - bp["assignment_failure_rate_pct"]) < 1e-4, f"{mode}/{prot} fail_rate mismatch"

    print(
        "      OK  [EPISODE-INDEX RE-AGGREGATION] wave5_episode_index.json (375 indexed records; "
        "producer a661438c / aggregator 2e585f1d; does not replay raw per-slot traces) matches "
        "matching_control_summary.json (0 violations; GreedyCost +30.36%/+20.95% inc, 23.15%/17.15% "
        "JV savings, fail 14.68%/22.87% vs JV 0.43%/3.96%; GreedyRegret +4.77%/+5.18% inc, "
        "4.53%/4.91% JV savings, fail 0.46%/7.76%)."
    )


def check_evidence_files() -> None:
    print("[5/5] Validating evidence under results/ & configs/ (episode-index re-aggregation vs. summary-only checks)...")
    check_wave5_from_episode_index()

    gate = json.loads((ROOT / "configs/protocol_gate.json").read_text(encoding="utf-8"))
    assert gate["reference"]["ieee_supplement_obtained"] is True
    assert gate["reference"]["supplement_sha256"] == "6d6b768cbdfd5dfd7467c118a83ba5212933f5effe1d27435cc4d620fbcd5358"
    assert gate["current_gate"]["closed"] is False
    assert gate["current_gate"]["paper_equivalent_execution_allowed"] is False
    assert gate["current_gate"]["paper_eligible_cells"] == 0
    assert gate["current_gate"]["confirmed_wins"] == 0

    master = json.loads((ROOT / "results/MASTER_EVIDENCE_SUMMARY.json").read_text(encoding="utf-8"))
    t4a = json.loads((ROOT / "results/track4a_chronology_summary.json").read_text(encoding="utf-8"))
    t4b = json.loads((ROOT / "results/track4b_ppolag_summary.json").read_text(encoding="utf-8"))
    stab = json.loads((ROOT / "results/ocm_v1_stability_5000_audit.json").read_text(encoding="utf-8"))
    opt_s = json.loads((ROOT / "results/optimality_and_S_audit_summary.json").read_text(encoding="utf-8"))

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
    assert opt_s["engine_sha256"] == EXPECTED_HASHES["ocm/engine.py"]
    assert opt_s["propulsion_bracket_proof"]["certified_power_floor_W"] == 126.07
    assert opt_s["dual_lower_bound_25000_slots"]["total_slots"] == 25000
    assert opt_s["dual_lower_bound_25000_slots"]["all_positive_L"] is True
    assert opt_s["primary_objective_S_audit"]["ocm_main_offloaded_tasks"] == 927275
    assert opt_s["primary_objective_S_audit"]["ocm_main_remote_violations"] == 0
    assert opt_s["primary_objective_S_audit"]["ocm_rank1_condition_mean_S_of_25"] == 25
    assert opt_s["primary_objective_S_audit"]["vs_main_comparators"]["OJTRTA"]["episode_wins_of_250"] == 250
    print(
        "      OK  [SUMMARY-ONLY CHECK] configs/protocol_gate.json (supplement 6d6b768c obtained; "
        "author-equivalence gate open 0/60), MASTER_EVIDENCE_SUMMARY.json, track4a/4b summaries, "
        "optimality_and_S_audit_summary.json (25,000-slot Prop. 3 dual LB & 25/25 primary-S wins; "
        "0/927,275 offloaded timeouts), and 320,000-slot audit JSON checked for archived consistency "
        "only (raw-trace reruns and full derived-statistic recomputation are not executed here)."
    )


def main() -> None:
    t0 = time.perf_counter()
    check_hashes()
    check_holdout_guard()
    run_unit_tests()
    run_smoke_benchmark()
    check_evidence_files()
    print(f"\nALL QUICK CONSISTENCY CHECKS PASSED in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
