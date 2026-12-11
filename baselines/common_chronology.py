"""Wave 4 Track 4A: Common-Chronology Evaluation (Slot-Start q(t) AND Post-Motion q(t+1)).

Evaluates locked OCM-v1 vs clean-room OJTRTA under THREE exact scoring conventions simultaneously:
  (1) native       : OCM-v1 at q(t), OJTRTA at q(t+1) fixed-phi (reproduces Table III & Fig. 8(c));
  (2) common_qt    : BOTH OCM-v1 and OJTRTA scored at slot-start positions q(t);
  (3) common_qnext : BOTH OCM-v1 and OJTRTA scored at post-motion positions q(t+1)
                     (both fixed-phi as in He et al. AND fresh full channel at q(t+1)).

Benchmarks:
  - Part 1: Tight deadlines T^max in {0.6, 0.7} s (5 dev seeds x 6 rep conditions = 60 pairs).
  - Part 2: Main T^max = 1.0 s benchmark (10 dev seeds x 25 unique conditions = 250 pairs).

Strict governance:
  - Read-only imports of locked ocm/engine.py and baseline helpers; zero writes outside results/.
  - Development seeds 76112501-76112510 only; holdout seeds 86111001-86111032 strictly untouched.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

BASELINES_DIR = Path(__file__).resolve().parent
ROOT = BASELINES_DIR.parent
OUT_DIR = ROOT / "results" / "chronology_runs"
if str(BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINES_DIR))
import wave1 as W  # noqa: E402
import wave3_common as C  # noqa: E402
import numpy as np  # noqa: E402

HEIGHTS = np.array([300.0, 100.0, 100.0, 100.0, 100.0])
BANDWIDTH = np.array([10.0, 5.0, 5.0, 5.0, 5.0]) * 1e6
SERVER0 = np.array([[500.0, 500.0], [100.0, 100.0], [100.0, 900.0], [900.0, 900.0], [900.0, 100.0]])
P_TX = 0.1
KAPPA = 1e-28
VARPI = 8.2e-9


def score_action_under_rates(
    rates: np.ndarray,
    data_bits: np.ndarray,
    cycles: np.ndarray,
    user_cpu: np.ndarray,
    server_cpu_hz: np.ndarray,
    assignment: np.ndarray,
    cpu_share: np.ndarray,
    bw_share: np.ndarray,
    deadline_s: float,
) -> dict:
    """Compute exact (cost, mean_delay, ud_energy, remote_viol, local_miss) for a given rate matrix."""
    M = len(data_bits)
    delay = cycles / user_cpu
    ud_e = KAPPA * (user_cpu ** 2) * cycles
    remote = assignment > 0
    if remote.any():
        s_idx = assignment[remote] - 1
        u_idx = np.flatnonzero(remote)
        r_sel = np.maximum(rates[s_idx, u_idx], 1e-12)
        tau_c = cycles[u_idx] / server_cpu_hz[s_idx]
        tau_r = data_bits[u_idx] / r_sel
        rd = tau_r / np.maximum(bw_share[u_idx], 1e-12)
        dl = tau_c / np.maximum(cpu_share[u_idx], 1e-12) + rd
        delay[u_idx] = dl
        ud_e[u_idx] = P_TX * rd
    cost = float(np.sum(0.7 * delay + 0.3 * ud_e))
    rem_viol = int(np.sum(delay[remote] > deadline_s + 1e-8))
    loc_miss = int(np.sum(delay[~remote] > deadline_s + 1e-8))
    return dict(
        cost=cost,
        delay=float(np.mean(delay)),
        ud_energy=float(np.sum(ud_e)),
        rem_viol=rem_viol,
        loc_miss=loc_miss,
    )


def run_pair(job: dict) -> dict:
    """Run paired OCM-v1 and OJTRTA on identical exogenous trace and score all 3 chronologies."""
    from clean_room_ojtrta.equations import rates_from_fixed_phi
    from clean_room_ojtrta.models import NetworkState, VirtualQueues

    seed = int(job["seed"])
    cond = job["cond"]
    deadline_s = float(job["deadline"])
    slots = int(job["slots"])
    C.check_eval_seed(seed)

    engine = W.load_engine()
    if W.sha256(W.ENGINE_PATH) != W.EXPECTED_ENGINE_SHA256:
        raise RuntimeError("engine.py hash mismatch!")

    trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    cpu_hz = np.array([30.0, cond["suav_cpu_ghz"], cond["suav_cpu_ghz"], cond["suav_cpu_ghz"], cond["suav_cpu_ghz"]]) * 1e9

    # --- 1. Run locked OCM-v1 via engine.run_episode and score under q(t), q(t+1)_fixedphi, q(t+1)_fresh ---
    spec = engine.canonical_spec(dict(
        users=int(cond["users"]),
        slots=slots,
        seed=seed,
        case_id=f"wave4a_{job['cond_key']}_{seed}",
        split="development",
        data_min_mbit=float(cond["data_min_mbit"]),
        data_max_mbit=float(cond["data_max_mbit"]),
        suav_cpu_ghz=float(cond["suav_cpu_ghz"]),
        deadline_s=deadline_s,
    ))
    ocm_res = engine.run_episode(spec)

    cfg_ref = W.reference_config(cond["suav_cpu_ghz"], 100.0, (70.0, 150.0))
    cfg_ref = dataclasses.replace(cfg_ref, deadline_s=deadline_s)

    ocm_acc = {k: {"cost": 0.0, "delay": 0.0, "ud_energy": 0.0, "rem_viol": 0, "loc_miss": 0}
               for k in ("qt", "qnext_fphi", "qnext_fresh")}
    ocm_suav_e = []
    ocm_gt220 = 0
    ocm_max_e = 0.0

    for tr, rec in zip(trace, ocm_res["slot_records"]):
        server_xy = np.asarray(rec["server_xy"], dtype=np.float64)
        next_xy = np.asarray(rec["next_server_xy"], dtype=np.float64)
        a = np.asarray(rec["assignment"], dtype=np.int64)
        z = np.asarray(rec["cpu_share"], dtype=np.float64)
        w = np.asarray(rec["bandwidth_share"], dtype=np.float64)
        cycles = tr["data_bits"] * tr["cycles_per_bit"]

        rates_qt = engine.channel_rates(tr["user_xy"], server_xy, HEIGHTS, BANDWIDTH, 2e9)
        s_qt = score_action_under_rates(rates_qt, tr["data_bits"], cycles, user_cpu, cpu_hz, a, z, w, deadline_s)
        rates_qnext_fresh = engine.channel_rates(tr["user_xy"], next_xy, HEIGHTS, BANDWIDTH, 2e9)
        s_qf = score_action_under_rates(rates_qnext_fresh, tr["data_bits"], cycles, user_cpu, cpu_hz, a, z, w, deadline_s)
        task_b = W._task_batch(cfg_ref, tr, user_cpu)
        st_tmp = NetworkState(server_xy[0].copy(), server_xy[1:].copy(), VirtualQueues(np.zeros(4), np.zeros(4)))
        snap_o = W.mean_snapshot(task_b, st_tmp, cfg_ref)
        rates_qnext_fphi = rates_qt.copy()
        rates_qnext_fphi[1:] = rates_from_fixed_phi(
            snap_o.phi_suav_m2, next_xy[1:], task_b.user_xy, cfg_ref.suav_height_m, cfg_ref.suav_bandwidth_hz
        )
        s_qp = score_action_under_rates(rates_qnext_fphi, tr["data_bits"], cycles, user_cpu, cpu_hz, a, z, w, deadline_s)

        for tag, sc in (("qt", s_qt), ("qnext_fphi", s_qp), ("qnext_fresh", s_qf)):
            for m in ("cost", "delay", "ud_energy", "rem_viol", "loc_miss"):
                ocm_acc[tag][m] += sc[m]

        suav_e_each = np.asarray(rec["suav_energy_j"], dtype=np.float64)
        ocm_suav_e.append(float(np.mean(suav_e_each)))
        mx = float(np.max(suav_e_each))
        ocm_max_e = max(ocm_max_e, mx)
        if mx > 220.0 + 1e-8:
            ocm_gt220 += 1

    # --- 2. Run clean-room OJTRTA and score under q(t), q(t+1)_fixedphi (native), q(t+1)_fresh ---
    solver = W.MethodSolver(cfg_ref, "OJTRTA")
    state = NetworkState(np.asarray(cfg_ref.luav_xy), np.asarray(cfg_ref.suav_initial_xy), VirtualQueues(np.zeros(4), np.zeros(4)))
    game_rng = np.random.default_rng(seed ^ 0x6D5544)

    oj_acc = {k: {"cost": 0.0, "delay": 0.0, "ud_energy": 0.0, "rem_viol": 0, "loc_miss": 0}
              for k in ("qt", "qnext_fphi", "qnext_fresh")}
    oj_suav_e = []
    oj_gt220 = 0
    oj_max_e = 0.0

    for tr in trace:
        task_b = W._task_batch(cfg_ref, tr, user_cpu)
        snap = W.mean_snapshot(task_b, state, cfg_ref)
        res = solver.solve_slot(state, task_b, game_rng, snap)
        r1 = res["stage1"].resources
        a = np.asarray(r1.assignment, dtype=np.int64)
        z = np.asarray(r1.cpu_share, dtype=np.float64)
        w = np.asarray(r1.bandwidth_share, dtype=np.float64)
        cycles = tr["data_bits"] * tr["cycles_per_bit"]

        cur_xy = np.vstack([state.luav_xy[None, :], state.suav_xy])
        nxt_xy = np.vstack([res["next_state"].luav_xy[None, :], res["next_state"].suav_xy])

        # Exact slot-start q(t) score
        rates_qt = snap.full_band_rates_bps
        s_qt = score_action_under_rates(rates_qt, tr["data_bits"], cycles, user_cpu, cpu_hz, a, z, w, deadline_s)
        # Native post-motion q(t+1) fixed-phi score (exact match to res["delay"], res["ud_energy"])
        rates_qnext_fphi = rates_qt.copy()
        rates_qnext_fphi[1:] = rates_from_fixed_phi(
            snap.phi_suav_m2, res["stage2"].next_suav_xy, task_b.user_xy, cfg_ref.suav_height_m, cfg_ref.suav_bandwidth_hz
        )
        s_qp = score_action_under_rates(rates_qnext_fphi, tr["data_bits"], cycles, user_cpu, cpu_hz, a, z, w, deadline_s)
        # Post-motion q(t+1) fresh full LoS/NLoS channel
        rates_qnext_fresh = engine.channel_rates(tr["user_xy"], nxt_xy, HEIGHTS, BANDWIDTH, 2e9)
        s_qf = score_action_under_rates(rates_qnext_fresh, tr["data_bits"], cycles, user_cpu, cpu_hz, a, z, w, deadline_s)

        for tag, sc in (("qt", s_qt), ("qnext_fphi", s_qp), ("qnext_fresh", s_qf)):
            for m in ("cost", "delay", "ud_energy", "rem_viol", "loc_miss"):
                oj_acc[tag][m] += sc[m]

        suav_e_each = np.asarray(res["compute_e"]) + np.asarray(res["prop_e"])
        oj_suav_e.append(float(np.mean(suav_e_each)))
        mx = float(np.max(suav_e_each))
        oj_max_e = max(oj_max_e, mx)
        if mx > 220.0 + 1e-8:
            oj_gt220 += 1
        state = res["next_state"]

    def finalize(acc, suav_e_list, gt220, max_e):
        out = {}
        for tag, d in acc.items():
            out[tag] = dict(
                cost=d["cost"] / slots,
                delay=d["delay"] / slots,
                ud_energy=d["ud_energy"],
                suav_energy=float(np.mean(suav_e_list)),
                rem_viol=int(d["rem_viol"]),
                loc_miss=int(d["loc_miss"]),
                slots_gt220=int(gt220),
                max_suav_e=float(max_e),
            )
        return out

    return dict(
        suite=job["suite"],
        deadline=deadline_s,
        cond_key=job["cond_key"],
        mode="upper" if cond["data_min_mbit"] < cond["data_max_mbit"] else "fixed",
        seed=seed,
        ocm=finalize(ocm_acc, ocm_suav_e, ocm_gt220, ocm_max_e),
        oj=finalize(oj_acc, oj_suav_e, oj_gt220, oj_max_e),
    )


def summarize_suite(records: list[dict], suite: str, ocm_tag: str, oj_tag: str) -> dict:
    sub = [r for r in records if r["suite"] == suite]
    by_key = {}
    for r in sub:
        by_key.setdefault((r["deadline"], r["cond_key"]), []).append(r)
    cells = []
    tot_ocm_rv = sum(r["ocm"][ocm_tag]["rem_viol"] for r in sub)
    tot_oj_rv = sum(r["oj"][oj_tag]["rem_viol"] for r in sub)
    tot_ocm_gt = sum(r["ocm"][ocm_tag]["slots_gt220"] for r in sub)
    tot_oj_gt = sum(r["oj"][oj_tag]["slots_gt220"] for r in sub)
    wins = {m: 0 for m in ("cost", "delay", "ud_energy", "suav_energy")}
    gains = {m: [] for m in ("cost", "delay", "ud_energy", "suav_energy")}
    for (dl, ck), grp in sorted(by_key.items()):
        row = {"deadline": dl, "cond": ck, "n_seeds": len(grp),
               "ocm_rem_viol": sum(r["ocm"][ocm_tag]["rem_viol"] for r in grp),
               "oj_rem_viol": sum(r["oj"][oj_tag]["rem_viol"] for r in grp)}
        for m in ("cost", "delay", "ud_energy", "suav_energy"):
            om = float(np.mean([r["ocm"][ocm_tag][m] for r in grp]))
            jm = float(np.mean([r["oj"][oj_tag][m] for r in grp]))
            imp = 100.0 * (jm - om) / max(abs(jm), 1e-12)
            row[f"ocm_{m}"] = om
            row[f"oj_{m}"] = jm
            row[f"{m}_imp_pct"] = imp
            if om < jm:
                wins[m] += 1
            gains[m].append(imp)
        cells.append(row)
    n_conds = len(cells)
    return dict(
        suite=suite,
        ocm_tag=ocm_tag,
        oj_tag=oj_tag,
        n_episodes=len(sub),
        n_conditions=n_conds,
        ocm_rem_viol=tot_ocm_rv,
        oj_rem_viol=tot_oj_rv,
        ocm_slots_gt220=tot_ocm_gt,
        oj_slots_gt220=tot_oj_gt,
        wins=wins,
        total_wins=sum(wins.values()),
        total_cells=4 * n_conds,
        mean_gain_pct={m: float(np.mean(gains[m])) for m in gains},
        min_gain_pct={m: float(np.min(gains[m])) for m in gains},
        max_gain_pct={m: float(np.max(gains[m])) for m in gains},
        cells=cells,
    )


def main():
    t0 = time.perf_counter()
    unique_conds = W.unique_conditions()
    rep_keys = ["M40_D0.2-1_F20", "M40_D1-1_F20", "M60_D0.2-1_F20", "M60_D1-1_F20", "M100_D0.2-1_F20", "M100_D1-1_F20"]

    jobs = []
    # Part 1: Tight deadlines T^max in {0.6, 0.7} s (5 seeds x 6 rep conditions x 2 = 60 pairs)
    for dl in (0.6, 0.7):
        for ck in rep_keys:
            for s in W.SEEDS_ALL[:5]:
                jobs.append(dict(suite="tight_06_07", deadline=dl, cond_key=ck, cond=unique_conds[ck], seed=s, slots=100))

    # Part 2: Main T^max = 1.0 s benchmark (10 seeds x 25 unique conditions = 250 pairs)
    for ck, cond in unique_conds.items():
        for s in W.SEEDS_ALL:
            jobs.append(dict(suite="main_10s", deadline=1.0, cond_key=ck, cond=cond, seed=s, slots=100))

    print(f"[Track 4A] Launching {len(jobs)} paired episodes on 12 workers...", flush=True)
    results = []
    with cf.ProcessPoolExecutor(max_workers=12) as ex:
        for idx, res in enumerate(ex.map(run_pair, jobs), 1):
            results.append(res)
            if idx % 50 == 0 or idx == len(jobs):
                print(f"[Track 4A] Completed {idx}/{len(jobs)} pairs ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {"elapsed_s": time.perf_counter() - t0, "suites": {}}
    for suite in ("tight_06_07", "main_10s"):
        summary["suites"][suite] = {
            "native": summarize_suite(results, suite, "qt", "qnext_fphi"),
            "common_qt": summarize_suite(results, suite, "qt", "qt"),
            "common_qnext_fphi": summarize_suite(results, suite, "qnext_fphi", "qnext_fphi"),
            "common_qnext_fresh": summarize_suite(results, suite, "qnext_fresh", "qnext_fresh"),
        }

    # Also compute upper/fixed split for main_10s under each convention (including shared D=0.2 in both 52-cell views)
    main_recs = [r for r in results if r["suite"] == "main_10s"]
    main_split = {}
    for label, ot, jt in (("native", "qt", "qnext_fphi"),
                          ("common_qt", "qt", "qt"),
                          ("common_qnext_fphi", "qnext_fphi", "qnext_fphi"),
                          ("common_qnext_fresh", "qnext_fresh", "qnext_fresh")):
        main_split[label] = {}
        for prot in ("upper", "fixed"):
            # Include D=0.2 condition in both upper & fixed 13-condition views (matching 52-cell unique grid)
            p_recs = [r for r in main_recs if r["mode"] == prot or r["cond_key"] == "M60_D0.2-0.2_F20"]
            by_c = {}
            for r in p_recs:
                by_c.setdefault(r["cond_key"], []).append(r)
            wins = {m: 0 for m in ("cost", "delay", "ud_energy", "suav_energy")}
            gains = {m: [] for m in ("cost", "delay", "ud_energy", "suav_energy")}
            for ck, grp in by_c.items():
                for m in wins:
                    om = float(np.mean([r["ocm"][ot][m] for r in grp]))
                    jm = float(np.mean([r["oj"][jt][m] for r in grp]))
                    if om < jm:
                        wins[m] += 1
                    gains[m].append(100.0 * (jm - om) / max(abs(jm), 1e-12))
            main_split[label][prot] = dict(
                unique_wins=sum(wins.values()),
                unique_total=4 * len(by_c),
                per_metric_wins=wins,
                mean_gain_pct={m: float(np.mean(gains[m])) for m in gains},
            )
    summary["main_10s_by_protocol"] = main_split

    (OUT_DIR / "track4a_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "track4a_raw.json").write_text(json.dumps(results))

    print("\n================ TRACK 4A RESULTS SUMMARY ================")
    for suite in ("tight_06_07", "main_10s"):
        print(f"\n--- Suite: {suite} ---")
        for conv, d in summary["suites"][suite].items():
            mg = d["mean_gain_pct"]
            print(f"  {conv:18s}: wins={d['total_wins']:3d}/{d['total_cells']:3d} | "
                  f"OCM_rv={d['ocm_rem_viol']:4d}, OJ_rv={d['oj_rem_viol']:4d} | "
                  f"OCM>220={d['ocm_slots_gt220']}, OJ>220={d['oj_slots_gt220']} | "
                  f"cost={mg['cost']:+.2f}%, del={mg['delay']:+.2f}%, udE={mg['ud_energy']:+.2f}%, suavE={mg['suav_energy']:+.2f}%")
    print("\n--- Main 1.0 s by protocol (52 unique cells each) ---")
    for conv, pd in main_split.items():
        for prot in ("upper", "fixed"):
            x = pd[prot]
            mg = x["mean_gain_pct"]
            print(f"  {conv:18s} {prot:5s}: {x['unique_wins']:2d}/{x['unique_total']} | "
                  f"cost={mg['cost']:+.2f}%, del={mg['delay']:+.2f}%, udE={mg['ud_energy']:+.2f}%, suavE={mg['suav_energy']:+.2f}%")


if __name__ == "__main__":
    main()
