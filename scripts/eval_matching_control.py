#!/usr/bin/env python3
"""Solver-Swap Matching Attribution Control: Exact Modified JV vs. Capacity-Respecting Greedy.

Replaces ONLY scipy.optimize.linear_sum_assignment inside OCM's fixed-quota evaluator
while keeping ALL other components identical to locked ocm/engine.py (SHA-256 1c070d54...):
  - Same certified causal motion (q', E^fl, residual cap_n)
  - Same slot-start rates R_{s,m}(q(t)) and uniform-share masked cost matrix
  - Same 57-request quota search rules/budget (P=8, G=6, RNG seed ^ 0x6E372A91)
  - Same R=3 primal-dual energy repair loop and dual-price update
  - Same exact_plan / decode_resources and lexicographic (S, C) objective (lambda=0.35)

Because incumbent updates can change leader-mixed children in later generations,
this script measures the total solver-swap effect under fixed search rules/budget.
Single-episode CLI wall-clock timings are quick local diagnostics; Table V in the
manuscript aggregates the archived 5-seed x 25-condition records in
results/wave5_episode_index.json and omits uncontrolled wall-clock comparisons.

Comparators:
  - OCM (jv)          : exact modified Jonker-Volgenant matching (SciPy)
  - OCM-GreedyCost    : ascending finite edge-cost capacity-respecting greedy
  - OCM-GreedyRegret  : Vogel-style regret-ordered capacity-respecting greedy

Only development seeds 76112501-76112510 are permitted; holdout seeds 86111001-86111032
are unconditionally rejected.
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

import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines"
if str(BASELINES) not in sys.path:
    sys.path.insert(0, str(BASELINES))

import wave1 as W  # noqa: E402


def greedy_cost_assign(augmented: np.ndarray, quota: np.ndarray) -> np.ndarray | None:
    """Assign each task once respecting exact integer quota by ascending finite edge cost."""
    M, _ = augmented.shape
    rem = quota.astype(np.int64).copy()
    owner = np.full(M, -1, dtype=np.int64)
    ms, ls = np.nonzero(np.isfinite(augmented))
    if ms.size < M:
        return None
    order = np.argsort(augmented[ms, ls], kind="mergesort")
    assigned = 0
    for idx in order:
        m = int(ms[idx])
        if owner[m] != -1:
            continue
        l = int(ls[idx])
        if rem[l] > 0:
            owner[m] = l
            rem[l] -= 1
            assigned += 1
            if assigned == M:
                break
    if assigned != M or np.any(rem != 0):
        return None
    return owner


def greedy_regret_assign(augmented: np.ndarray, quota: np.ndarray) -> np.ndarray | None:
    """Vogel-style regret greedy: prioritize tasks with largest 2nd-best minus best finite cost."""
    M, L = augmented.shape
    rem = quota.astype(np.int64).copy()
    owner = np.full(M, -1, dtype=np.int64)
    unassigned = np.ones(M, dtype=bool)
    for _ in range(M):
        avail = rem > 0
        sub = np.where(avail[None, :], augmented, np.inf)
        sub_u = sub[unassigned]
        idx_u = np.flatnonzero(unassigned)
        part = np.sort(sub_u, axis=1)
        best = part[:, 0]
        if np.any(~np.isfinite(best)):
            return None
        second = part[:, 1] if L > 1 else np.full(len(idx_u), np.inf)
        regret = np.where(np.isfinite(second), second - best, 1e18 - best)
        m = int(idx_u[int(np.argmax(regret))])
        l = int(np.argmin(sub[m]))
        if not np.isfinite(sub[m, l]) or rem[l] <= 0:
            return None
        owner[m] = l
        rem[l] -= 1
        unassigned[m] = False
    if np.any(rem != 0):
        return None
    return owner


def evaluate_quota_custom(quota, c, count, cache, assign_mode: str, engine):
    quota = np.asarray(quota, dtype=np.int64)
    key = tuple(quota)
    count["quota_requests"] += 1
    if key in cache:
        count["quota_cache_hits"] += 1
        return cache[key]
    base = engine.cost_matrix(quota, c)
    penalty = np.zeros(5)
    for iteration in range(c["repair_rounds"]):
        augmented = base.copy()
        for s in range(1, 5):
            if c["cap"][s] > 0:
                augmented[:, s + 1] += penalty[s] * (8.2e-9 * c["cycles"] / c["cap"][s])
        count["hungarian_calls"] += 1
        if assign_mode == "jv":
            seats = np.repeat(np.arange(6), quota)
            try:
                _, cols = engine.linear_sum_assignment(augmented[:, seats])
                owner = seats[cols]
            except ValueError:
                owner = None
        elif assign_mode == "greedy_cost":
            owner = greedy_cost_assign(augmented, quota)
        elif assign_mode == "greedy_regret":
            owner = greedy_regret_assign(augmented, quota)
        else:
            raise ValueError(assign_mode)
        if owner is None:
            count["matching_infeasible"] += 1
            cache[key] = None
            return None
        assert np.array_equal(np.bincount(owner, minlength=6), quota)
        energy = np.array([0.0] + [8.2e-9 * c["cycles"][owner == s + 1].sum() for s in range(1, 5)])
        overloaded = energy > c["cap"] + 1e-10
        if not overloaded.any():
            result = engine.exact_plan(owner, c, count)
            if result is None:
                count["matching_infeasible"] += 1
                cache[key] = None
                return None
            result["uniform_surrogate_score"] = float(base[np.arange(c["users"]), owner].sum())
            assert result["score"] <= result["uniform_surrogate_score"] + 1e-10
            count["feasible_quota_candidates"] += 1
            cache[key] = result
            return result
        if iteration + 1 < c["repair_rounds"]:
            count["energy_repair_reassignments"] += 1
            for s in np.flatnonzero(overloaded):
                penalty[s] += 0.1 * (energy[s] / max(c["cap"][s], 1e-12) - 1.0 + 0.05)
    count["energy_repair_failed"] += 1
    cache[key] = None
    return None


def search_quotas_custom(c, rng, spec, assign_mode: str, engine):
    population, generations = spec["population"], spec["generations"]
    count = engine.new_counters()
    cache = {}
    n = c["users"]
    best = evaluate_quota_custom(np.r_[n, np.zeros(5, dtype=int)], c, count, cache, assign_mode, engine)
    quotas = [engine.balanced_quota(n, int(round(n * f))) for f in np.linspace(0.15, 1.0, population)]
    values = []
    for q in quotas:
        plan = evaluate_quota_custom(q, c, count, cache, assign_mode, engine)
        values.append(plan)
        if plan and (plan["score"], plan["cost"]) < (best["score"], best["cost"]):
            best = plan
    for generation in range(generations):
        leader = np.array(best["quota"])
        for member, q in enumerate(list(quotas)):
            if generation % 2 == 0:
                child = engine.mixed_quota(q, leader)
                count["leader_quota_combinations"] += 1
            else:
                child = q.copy()
            source = int(rng.choice(np.flatnonzero(child > 0)))
            destination = int(rng.integers(0, 5))
            destination += int(destination >= source)
            transfer = min(int(child[source]), int(rng.integers(1, 4)))
            child[source] -= transfer
            child[destination] += transfer
            count["quota_migrations"] += 1
            plan = evaluate_quota_custom(child, c, count, cache, assign_mode, engine)
            old = values[member]
            if plan and (old is None or (plan["score"], plan["cost"]) < (old["score"], old["cost"])):
                quotas[member], values[member] = child, plan
            if plan and (plan["score"], plan["cost"]) < (best["score"], best["cost"]):
                best = plan
    return best, count


def run_episode(assign_mode: str, seed: int, users: int, protocol: str, data_max: float, suav_cpu: float, slots: int) -> dict:
    W.check_seed(seed)
    engine = W.load_engine()
    dmin = 0.2 if protocol == "upper" else data_max
    spec = engine.canonical_spec(dict(
        users=users, slots=slots, seed=seed,
        case_id=f"match_ctrl_{assign_mode}_{seed}", split="development",
        data_min_mbit=dmin, data_max_mbit=data_max, suav_cpu_ghz=suav_cpu,
    ))
    trace, user_cpu = W.make_trace(seed, users, dmin, data_max, slots)
    server_xy = np.array([[500.0, 500.0], [100.0, 100.0], [100.0, 900.0], [900.0, 900.0], [900.0, 100.0]])
    search_rng = np.random.default_rng(int(seed) ^ 0x6E372A91)

    costs, delays, udes, suaves, walls = [], [], [], [], []
    rem_viol = 0
    slots_gt220 = 0
    infeas_q = 0
    req_q = 0
    for tr in trace:
        t0 = time.perf_counter()
        cycles = tr["data_bits"] * tr["cycles_per_bit"]
        ctx = engine.prepare_context(
            tr["user_xy"], tr["velocity"], server_xy,
            tr["data_bits"], cycles, user_cpu, spec,
        )
        plan, cnt = search_quotas_custom(ctx, search_rng, spec, assign_mode, engine)
        wall = time.perf_counter() - t0
        owner = plan["owner"]
        delay = plan["delay"]
        se = plan["suav_energy"]
        costs.append(float(plan["cost"]))
        delays.append(float(delay.mean()))
        udes.append(float(plan["E"]))
        suaves.append(float(se.mean()))
        walls.append(wall)
        rem_viol += int(np.sum(delay[owner > 0] > 1.0 + 1e-8))
        slots_gt220 += int(float(se.max()) > 220.0 + 1e-8)
        infeas_q += int(cnt["matching_infeasible"])
        req_q += int(cnt["quota_requests"] - cnt["quota_cache_hits"])
        server_xy = ctx["qnext"]

    return {
        "mode": assign_mode,
        "ud_total_cost": float(np.mean(costs)),
        "mean_task_delay_s": float(np.mean(delays)),
        "ud_cumulative_energy_j": float(np.sum(udes)),
        "suav_mean_energy_j": float(np.mean(suaves)),
        "wall_mean_ms": float(np.mean(walls) * 1000.0),
        "rem_viol": rem_viol,
        "slots_gt220": slots_gt220,
        "assignment_failure_rate_pct": 100.0 * infeas_q / max(req_q, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Solver-Swap JV vs. Greedy Matching Attribution Control")
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--protocol", choices=["upper", "fixed"], default="upper")
    ap.add_argument("--data-max", type=float, default=1.0)
    ap.add_argument("--suav-cpu", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=76112501)
    ap.add_argument("--slots", type=int, default=100)
    args = ap.parse_args()

    print(f"Solver-Swap Matching Control (M={args.users}, {args.protocol}, D={args.data_max} Mb, F={args.suav_cpu} GHz, seed={args.seed}, T={args.slots})")
    print(f"{'Assigner':<18} | {'UD Cost':>8} | {'Delay (s)':>9} | {'UD E (J)':>8} | {'SUAV E':>7} | {'Wall ms':>7} | {'AssignFail%':>11} | {'Viol':>4}")
    print("-" * 90)
    base = None
    for mode, label in [("jv", "OCM (Modified JV)"), ("greedy_cost", "OCM-GreedyCost"), ("greedy_regret", "OCM-GreedyRegret")]:
        r = run_episode(mode, args.seed, args.users, args.protocol, args.data_max, args.suav_cpu, args.slots)
        if mode == "jv":
            base = r
            delta = ""
        else:
            dc = 100.0 * (r["ud_total_cost"] - base["ud_total_cost"]) / base["ud_total_cost"]
            delta = f" ({dc:+.2f}% cost)"
        print(
            f"{label:<18} | {r['ud_total_cost']:8.3f} | {r['mean_task_delay_s']:9.4f} | "
            f"{r['ud_cumulative_energy_j']:8.2f} | {r['suav_mean_energy_j']:7.2f} | "
            f"{r['wall_mean_ms']:7.2f} | {r['assignment_failure_rate_pct']:10.2f}% | "
            f"{r['rem_viol'] + r['slots_gt220']:4d}{delta}"
        )
    print("Note: CLI Wall ms is a single-episode local diagnostic; Table V aggregates archived 5-seed runs in results/wave5_episode_index.json.")


if __name__ == "__main__":
    main()
