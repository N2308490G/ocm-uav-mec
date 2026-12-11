"""OCM-v2 (S-OCM): deterministic spectral-guided occupancy matching — isolated Wave 2 prototype.

Status: exploratory prototype evaluated in Supplementary Material Section S-III. It is NOT the locked paper
algorithm (OCM remains frozen in ocm/engine.py, SHA-256 1c070d54...). It reuses the frozen
engine's physical primitives read-only (channel_rates, certified_causal_motion, decode_resources,
spectral_load) and changes only the per-slot discrete search and the assignment mask/repair.

Determinism: the controller uses no random number generator.  Tie-breaking is by index order and
SciPy's deterministic linear_sum_assignment.

Hard certificates on every returned plan (asserted):
    remote delay <= T + 1e-8; share sums <= 1 + 1e-8; SUAV compute+flight <= E_bud + 1e-8;
    motion from the frozen certified causal motion (separation >= d_min - 1e-9, step <= v_ocm).
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _k, _v in {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}.items():
    os.environ[_k] = _v

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

VARPI = 8.2e-9
P_TX = 0.1
HEIGHTS = np.array([300., 100., 100., 100., 100.])
BANDWIDTH = np.array([10., 5., 5., 5., 5.]) * 1e6
RHO_TOL = 2e-12
DEFAULT = {"lam": 0.35, "R": 4, "Q_max": 30, "mask": "spectral", "refine": True, "decode": "spectral",
           "deltas_b1": (4, 2, 1), "b2_sweeps": 3, "b2_deltas": (2, 1), "seed_fracs": tuple(np.linspace(0.2, 1.0, 7))}


# ---------------------------------------------------------------------------
# Spectral primitives (Lemma 1) and Hellmann-Feynman marginal load
# ---------------------------------------------------------------------------
def perron(an: np.ndarray, bn: np.ndarray) -> tuple[float, float]:
    """Return (rho, r) for normalized loads; r = Perron eigenvector ratio of [[A,C],[C,B]]."""
    A, B, C = float(an.sum()), float(bn.sum()), float(np.sqrt(an * bn).sum())
    rho = .5 * (A + B + np.hypot(A - B, 2 * C))
    if C <= 0:
        return rho, 0.0
    r = C / (rho - B) if A >= B else (rho - A) / C
    return float(rho), float(r)


def marginal_load(an: np.ndarray, bn: np.ndarray, r: float) -> np.ndarray:
    """Hellmann-Feynman marginal of rho for adding a task with loads (an, bn):
    mu = (u . v)^2 with unit Perron vector u = (1, r)/sqrt(1+r^2), v = (sqrt a, sqrt b)."""
    return (an + 2 * r * np.sqrt(an * bn) + r * r * bn) / (1 + r * r)


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
def build_context(engine, spec, user_xy, velocity, server_xy, data, cycles, user_cpu, rates=None, lam=0.35):
    next_xy, flight, distance, mode, attempts = engine.certified_causal_motion(user_xy, velocity, server_xy, cycles, spec)
    if rates is None:
        rates = engine.channel_rates(user_xy, server_xy, HEIGHTS, BANDWIDTH, spec["carrier_hz"])
    cpu = np.array([30., *([spec["suav_cpu_ghz"]] * 4)]) * 1e9
    a = cycles[None, :] / cpu[:, None]
    b = data[None, :] / rates
    T = float(spec["deadline_s"])
    ld = cycles / user_cpu
    le = 1e-28 * user_cpu ** 2 * cycles
    lc = .7 * ld + .3 * le
    return dict(a=a, b=b, an=a / T, bn=b / T, T=T, cycles=cycles, ld=ld, le=le, lc=lc,
                C0=max(float(lc.sum()), 1e-12), E0=max(float(le.sum()), 1e-12),
                cap=np.r_[np.inf, np.maximum(0., spec["energy_budget_j"] - flight)], flight=flight,
                next_xy=next_xy, path_distance=distance, motion_mode=mode, users=len(data), lam=lam,
                rates=rates)


def score(C, E, c):
    return (1 - c["lam"]) * C / c["C0"] + c["lam"] * E / c["E0"]


def base_matrix(quota, c, mask):
    n = c["users"]
    base = np.full((n, 6), np.inf)
    base[:, 0] = score(c["lc"], c["le"], c)
    for s in range(5):
        k = int(quota[s + 1])
        if not k:
            continue
        ud = k * (c["a"][s] + c["b"][s])
        ue = P_TX * k * c["b"][s]
        value = score(.7 * ud + .3 * ue, ue, c)
        if mask == "uniform":
            allowed = ud <= c["T"] + 1e-12
        else:  # necessary individual deadline mask
            allowed = c["a"][s] + c["b"][s] <= c["T"] + 1e-12
        if s:
            allowed &= VARPI * c["cycles"] <= c["cap"][s] + 1e-10
        base[:, s + 1] = np.where(allowed, value, np.inf)
    return base


# ---------------------------------------------------------------------------
# Fixed-quota evaluation with unified energy + Perron spectral primal-dual repair
# ---------------------------------------------------------------------------
def decode_groups(owner, c, engine, decode_mode, cnt):
    n = c["users"]
    delay, energy = c["ld"].copy(), c["le"].copy()
    cpu, band = np.zeros(n), np.zeros(n)
    ec, rho_s = np.zeros(5), np.zeros(5)
    for s in range(5):
        ids = np.flatnonzero(owner == s + 1)
        k = len(ids)
        if s:
            ec[s] = VARPI * c["cycles"][ids].sum()
        if not k:
            continue
        a, b = c["a"][s, ids], c["b"][s, ids]
        ud, ue = k * (a + b), P_TX * k * b
        uniform_ok = bool(np.max(ud) <= c["T"] + 1e-10)
        if decode_mode == "uniform":
            if not uniform_ok:
                return None
            z = w = np.full(k, 1.0 / k)
            dl, rd = ud, k * b
            cnt["uniform_decode_groups"] += 1
        else:
            r = engine.decode_resources(a, b, c["T"])
            if not r["feasible"]:
                raise AssertionError("decoder infeasible after rho check")
            zs, ws = np.sqrt(a) / np.sqrt(a).sum(), np.sqrt(b) / np.sqrt(b).sum()
            if np.all(a / zs + b / ws <= c["T"] + 1e-12):
                cnt["sqrt_direct"] += 1
            else:
                cnt["bisection"] += 1
            z, w, dl, rd = r["cpu"], r["bandwidth"], r["delay"], r["radio_delay"]
            dE = P_TX * float(rd.sum())
            dC = .7 * float(dl.sum()) + .3 * dE
            uC = float((.7 * ud + .3 * ue).sum())
            if uniform_ok and score(dC, dE, c) > score(uC, float(ue.sum()), c) + 1e-12:
                z = w = np.full(k, 1.0 / k)
                dl, rd = ud, k * b
                cnt["uniform_fallback"] += 1
        if not uniform_ok:
            cnt["non_uniform_admitted"] += 1
        cnt["groups"] += 1
        delay[ids], energy[ids], cpu[ids], band[ids] = dl, P_TX * rd, z, w
        rho_s[s] = perron(c["an"][s, ids], c["bn"][s, ids])[0]
        if dl.max() > c["T"] + 1e-8 or z.sum() > 1 + 1e-8 or w.sum() > 1 + 1e-8:
            raise AssertionError("v2 hard certificate failed (deadline/shares)")
    if np.any(ec > c["cap"] + 1e-8):
        raise AssertionError("v2 hard certificate failed (energy)")
    C, E = float((.7 * delay + .3 * energy).sum()), float(energy.sum())
    suav = ec[1:] + c["flight"]
    if np.any(suav > 220. + 1e-8):
        raise AssertionError("v2 hard certificate failed (per-slot SUAV energy)")
    return dict(owner=owner.copy(), delay=delay, ud_energy=energy, cpu_share=cpu, bandwidth_share=band, cost=C, E=E,
                score=score(C, E, c), suav_energy=suav, compute_j=ec[1:], rho=rho_s,
                quota=np.bincount(owner, minlength=6))


def evaluate_quota(quota, c, engine, opt, cnt, cache):
    key = tuple(int(x) for x in quota)
    cnt["quota_requests"] += 1
    if key in cache:
        cnt["cache_hits"] += 1
        return cache[key]
    cnt["unique_quotas"] += 1
    quota = np.asarray(key)
    if quota.min() < 0 or quota.sum() != c["users"]:
        raise ValueError("invalid quota")
    seats = np.repeat(np.arange(6), quota)
    base = base_matrix(quota, c, opt["mask"])
    pi_E, pi_rho = np.zeros(5), np.zeros(5)
    r_ratio = np.zeros(5)
    result = None
    for it in range(opt["R"]):
        aug = base.copy()
        for s in range(1, 5):
            if pi_E[s] > 0 and c["cap"][s] > 0:
                aug[:, s + 1] += pi_E[s] * (VARPI * c["cycles"] / c["cap"][s])
        for s in range(5):
            if pi_rho[s] > 0:
                aug[:, s + 1] += pi_rho[s] * marginal_load(c["an"][s], c["bn"][s], r_ratio[s])
        cnt["lsa_calls"] += 1
        try:
            rows, cols = linear_sum_assignment(aug[:, seats])
        except ValueError:
            cnt["matching_infeasible"] += 1
            cache[key] = None
            return None
        owner = seats[cols]
        if not np.array_equal(np.bincount(owner, minlength=6), quota):
            raise AssertionError("exact occupancy violated")
        ec = np.array([0.] + [VARPI * c["cycles"][owner == s + 1].sum() for s in range(1, 5)])
        e_over = ec > c["cap"] + 1e-10
        rho = np.zeros(5)
        rr = np.zeros(5)
        for s in range(5):
            ids = np.flatnonzero(owner == s + 1)
            if len(ids):
                rho[s], rr[s] = perron(c["an"][s, ids], c["bn"][s, ids])
        s_over = rho > 1.0 + RHO_TOL
        if not e_over.any() and not s_over.any():
            result = decode_groups(owner, c, engine, opt["decode"], cnt)
            if result is not None:
                result["repair_rounds"] = it
            break
        if it + 1 < opt["R"]:
            if e_over.any():
                cnt["energy_repair_rounds"] += 1
            if s_over.any():
                cnt["spectral_repair_rounds"] += 1
            for s in np.flatnonzero(e_over):
                pi_E[s] += 0.1 * (ec[s] / max(c["cap"][s], 1e-12) - 1.0 + 0.05)
            for s in np.flatnonzero(s_over):
                r_ratio[s] = rr[s]
                pi_rho[s] += 0.25 * (rho[s] - 1.0 + 0.05)
    if result is None:
        cnt["repair_failed"] += 1
    cache[key] = result
    return result


def better(p, q):
    return p is not None and (q is None or (p["score"], p["cost"]) < (q["score"], q["cost"]))


def lr_round(x: np.ndarray, total: int) -> np.ndarray:
    out = np.floor(x).astype(int)
    order = np.argsort(-(x - out), kind="stable")
    out[order[:int(total - out.sum())]] += 1
    return out


def capacity_weights(c):
    """w_s = min(K^rho_s, K^E_s): K^rho_s = max{k : sum of k smallest (a+b)/T <= 1} (a sufficient
    spectral-feasible count, since rho <= A + B); K^E_n = max{k : sum of k smallest varpi*c <= cap_n}."""
    w = np.zeros(5)
    for s in range(5):
        x = np.sort(c["an"][s] + c["bn"][s])
        k_rho = int(np.searchsorted(np.cumsum(x), 1.0, side="right"))
        if s:
            e = np.sort(VARPI * c["cycles"])
            k_e = int(np.searchsorted(np.cumsum(e), c["cap"][s] + 1e-10, side="right")) if c["cap"][s] > 0 else 0
            w[s] = min(k_rho, k_e)
        else:
            w[s] = k_rho
    return w.astype(float)


def load_index(plan, c):
    li = np.zeros(5)
    for s in range(5):
        li[s] = plan["rho"][s] if plan is not None else 0.0
        if s:
            ratio = (plan["compute_j"][s - 1] / c["cap"][s]) if (plan is not None and c["cap"][s] > 0) else (np.inf if c["cap"][s] <= 0 else 0.0)
            li[s] = max(li[s], ratio)
    return li


def search(c, engine, opt, cnt):
    cache = {}
    n = c["users"]
    best = evaluate_quota(np.r_[n, np.zeros(5, int)], c, engine, opt, cnt, cache)
    w = capacity_weights(c)
    cnt["weights"] = w.tolist()
    if w.sum() > 0:
        for f in opt["seed_fracs"]:
            o = int(round(n * f))
            remote = lr_round(o * w / w.sum(), o)
            p = evaluate_quota(np.r_[n - o, remote], c, engine, opt, cnt, cache)
            if better(p, best):
                best = p
    if not opt["refine"] or w.sum() == 0:
        return best, cache
    eligible = np.array([w[s] > 0 and (s == 0 or c["cap"][s] > 0) for s in range(5)])

    def budget_left():
        return cnt["unique_quotas"] < opt["Q_max"]

    # B1: 1-D offload-count zoom
    for d in opt["deltas_b1"]:
        improved = True
        while improved and budget_left():
            improved = False
            q = np.asarray(best["quota"]).copy()
            li = load_index(best, c)
            cands = []
            if q[0] >= d and eligible.any():
                s = int(np.argmin(np.where(eligible, li, np.inf)))
                qq = q.copy(); qq[0] -= d; qq[s + 1] += d; cands.append(qq)
            holders = np.array([q[s + 1] >= d for s in range(5)])
            if holders.any():
                s = int(np.argmax(np.where(holders, li, -np.inf)))
                qq = q.copy(); qq[s + 1] -= d; qq[0] += d; cands.append(qq)
            for qq in cands:
                if not budget_left() and tuple(qq) not in cache:
                    break
                p = evaluate_quota(qq, c, engine, opt, cnt, cache)
                if better(p, best):
                    best, improved = p, True
                    cnt["b1_moves"] += 1
                    break
    # B2: deterministic server rebalancing
    for _ in range(opt["b2_sweeps"]):
        if not budget_left():
            break
        q = np.asarray(best["quota"]).copy()
        li = load_index(best, c)
        nonempty = np.array([q[s + 1] > 0 for s in range(5)])
        if not nonempty.any():
            break
        s_hi = int(np.argmax(np.where(nonempty, li, -np.inf)))
        lo_mask = eligible.copy(); lo_mask[s_hi] = False
        s_lo = int(np.argmin(np.where(lo_mask, li, np.inf))) if lo_mask.any() else None
        cands = []
        for d in opt["b2_deltas"]:
            if s_lo is not None and q[s_hi + 1] >= d:
                qq = q.copy(); qq[s_hi + 1] -= d; qq[s_lo + 1] += d; cands.append(qq)
            if s_lo is not None and q[0] >= d:
                qq = q.copy(); qq[0] -= d; qq[s_lo + 1] += d; cands.append(qq)
            if q[s_hi + 1] >= d:
                qq = q.copy(); qq[s_hi + 1] -= d; qq[0] += d; cands.append(qq)
        step_best = None
        for qq in cands:
            if not budget_left() and tuple(qq) not in cache:
                break
            p = evaluate_quota(qq, c, engine, opt, cnt, cache)
            if better(p, best) and better(p, step_best):
                step_best = p
        if step_best is None:
            break
        best = step_best
        cnt["b2_moves"] += 1
    return best, cache


COUNTERS = ("quota_requests", "unique_quotas", "cache_hits", "lsa_calls", "matching_infeasible", "repair_failed",
            "energy_repair_rounds", "spectral_repair_rounds", "groups", "sqrt_direct", "bisection", "uniform_fallback",
            "non_uniform_admitted", "uniform_decode_groups", "b1_moves", "b2_moves")


def solve_slot(engine, spec, user_xy, velocity, server_xy, data, cycles, user_cpu, rates=None, options=None):
    opt = dict(DEFAULT)
    opt.update(options or {})
    t0 = time.perf_counter()
    c = build_context(engine, spec, user_xy, velocity, server_xy, data, cycles, user_cpu, rates, opt["lam"])
    cnt = {k: 0 for k in COUNTERS}
    plan, _ = search(c, engine, opt, cnt)
    if plan is None:
        raise ArithmeticError("no certified plan (all-local must always be feasible)")
    wall = time.perf_counter() - t0
    if not np.array_equal(np.bincount(plan["owner"], minlength=6), plan["quota"]):
        raise ArithmeticError("final occupancy mismatch")
    step = np.linalg.norm(c["next_xy"][1:] - server_xy[1:], axis=1)
    return dict(plan=plan, next_xy=c["next_xy"], path_distance=c["path_distance"], wall=wall, counters=cnt,
                max_step_m=float(step.max()), flight=c["flight"], motion_mode=c["motion_mode"])
