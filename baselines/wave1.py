"""Wave 1 IEEE ToN strengthening suite: shared library.

Classification of every result produced with this module:
    sameclass_development_non_author_equivalent, formal_eligible=0/60, formal_confirmed=0/60.

Isolation rules implemented here:
  * CPU-only, single-threaded BLAS in every process (set before numpy import).
  * No bytecode is written next to the frozen sources (sys.dont_write_bytecode).
  * The frozen OCM engine is imported read-only from ocm/engine.py after a
    SHA-256 check; it is never edited or monkeypatched.  Ablations change only
    documented spec keys accepted by ``canonical_spec``.
  * Clean-room OJTRTA modules are imported read-only; baselines are subclasses /
    wrappers defined in this file.
  * Holdout seeds 86111001-86111032 are rejected.
"""
from __future__ import annotations

import os
import sys

for _k, _v in {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}.items():
    os.environ[_k] = _v
sys.dont_write_bytecode = True

import dataclasses
import gzip
import hashlib
import importlib.util
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

BASELINES_DIR = Path(__file__).resolve().parent
PROJECT = BASELINES_DIR.parent
OUT = PROJECT / "results"
ENGINE_PATH = PROJECT / "ocm" / "engine.py"
EXPECTED_ENGINE_SHA256 = "1c070d546999fec079ed131e3fceb2c22b6103f02604d8a2b9b3f370649e863a"
REFERENCE_CONFIG = PROJECT / "configs" / "reference_pilot_config.json"
EXPECTED_REFERENCE_CONFIG_SHA256 = "61ae310243332c7343ff619432375a75b3eca562c74a736c050417a3f8e3faf2"
SCALED_TRAJECTORY = BASELINES_DIR / "scaled_trajectory.py"
EXPECTED_SCALED_SHA256 = "6f5547ef76657a7e81647710eb35c0495b593771a22156c3b2836fbd1d03133f"
HOLDOUT = range(86111001, 86111033)
CLASSIFICATION = {"classification": "sameclass_development_non_author_equivalent",
                  "formal_eligible": "0/60", "formal_confirmed": "0/60", "sota_established": False}
SEEDS_ALL = list(range(76112501, 76112511))

for p in (str(PROJECT), str(BASELINES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_seed(seed: int) -> None:
    if int(seed) in HOLDOUT:
        raise ValueError("reserved holdout seed is forbidden")
    if int(seed) not in SEEDS_ALL:
        raise ValueError("Wave 1 uses only development seeds 76112501-76112510")


def atomic_json(path: Path, obj, gz: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    data = json.dumps(obj, allow_nan=False, separators=(",", ":"), default=_json_default).encode()
    if gz:
        data = gzip.compress(data, compresslevel=6)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# Frozen engine (read-only import)
# ---------------------------------------------------------------------------
_ENGINE = None


def load_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    actual = sha256(ENGINE_PATH)
    if actual != EXPECTED_ENGINE_SHA256:
        raise RuntimeError(f"frozen engine hash mismatch {actual}")
    spec = importlib.util.spec_from_file_location("ocm_v1_frozen_engine_readonly", ENGINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.SOURCE_SHA256 != EXPECTED_ENGINE_SHA256:
        raise RuntimeError("imported engine reports a different hash")
    _ENGINE = module
    return module


# ---------------------------------------------------------------------------
# Scenario grid and physical-condition deduplication
# ---------------------------------------------------------------------------
def scenario_grid():
    from clean_room_ojtrta.protocols import scenario_grid as g
    return g()


def condition(mode: str, s: dict) -> dict:
    axis = float(s["data_axis_mbit"])
    return {"users": int(s["users"]), "data_min_mbit": 0.2 if mode == "upper" else axis,
            "data_max_mbit": axis, "suav_cpu_ghz": float(s["suav_cpu_ghz"])}


def cond_key(c: dict) -> str:
    return f"M{c['users']}_D{c['data_min_mbit']:g}-{c['data_max_mbit']:g}_F{c['suav_cpu_ghz']:g}"


def display_cells():
    """60-cell display grid per protocol -> unique physical conditions."""
    cells = []
    for mode in ("upper", "fixed"):
        for s in scenario_grid():
            c = condition(mode, s)
            cells.append({"mode": mode, "group": f"{mode}_{s['axis']}_{s['value']}", "axis": s["axis"],
                          "value": s["value"], "cond": cond_key(c), **c})
    return cells


def unique_conditions():
    seen = {}
    for cell in display_cells():
        seen.setdefault(cell["cond"], {k: cell[k] for k in ("users", "data_min_mbit", "data_max_mbit", "suav_cpu_ghz")})
    return seen


# ---------------------------------------------------------------------------
# Exogenous trace: exact replica of the engine's physical RNG stream
# ---------------------------------------------------------------------------
def make_trace(seed: int, users: int, data_min: float, data_max: float, slots: int = 100, area: float = 1000.0):
    engine = load_engine()
    physical = np.random.default_rng(int(seed))
    xy = physical.uniform(0, area, (users, 2))
    angles = physical.uniform(0, 2 * np.pi, users)
    mean_velocity = np.column_stack((np.cos(angles), np.sin(angles)))
    velocity = mean_velocity.copy()
    user_cpu = physical.choice([1., 1.5, 2.], users) * 1e9
    out = []
    for _ in range(slots):
        data = physical.uniform(data_min, data_max, users) * 1e6
        eta = physical.uniform(500., 1500., users)
        out.append({"user_xy": xy.copy(), "velocity": velocity.copy(), "data_bits": data, "cycles_per_bit": eta})
        xy, reflected = engine.reflect_positions(xy, velocity, area)
        velocity = .9 * reflected + .1 * mean_velocity + np.sqrt(1 - .9 ** 2) * physical.normal(0, 2., velocity.shape)
    return out, user_cpu


# ---------------------------------------------------------------------------
# OCM-v1 native episode (unmodified engine) + derived audit rows + decoder replay
# ---------------------------------------------------------------------------
OCM_DEFAULTS = {"population": 8, "generations": 6, "ocm_energy_repair_rounds": 3,
                "ocm_motion_speed_mps": 10.0, "ocm_energy_score_weight": 0.35}


def run_ocm_episode(seed: int, cond: dict, overrides: dict | None = None, slots: int = 100,
                    decoder_replay: bool = False, keep_records: bool = False) -> dict:
    check_seed(seed)
    engine = load_engine()
    overrides = dict(overrides or {})
    spec = engine.canonical_spec(dict(users=int(cond["users"]), slots=slots, seed=int(seed),
                                      case_id=f"wave1_{cond_key(cond)}_{seed}", split="development",
                                      data_min_mbit=float(cond["data_min_mbit"]),
                                      data_max_mbit=float(cond["data_max_mbit"]),
                                      suav_cpu_ghz=float(cond["suav_cpu_ghz"]), **overrides))
    t0 = time.perf_counter()
    result = engine.run_episode(spec)
    wall = time.perf_counter() - t0
    trace, user_cpu = make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    trace_identical = all(
        np.array_equal(r["user_xy"], tr["user_xy"]) and np.array_equal(r["data_bits"], tr["data_bits"])
        and np.array_equal(r["cycles_per_bit"], tr["cycles_per_bit"])
        and np.array_equal(r["observed_velocity"], tr["velocity"])
        for r, tr in zip(result["slot_records"], trace)) and np.array_equal(result["slot_records"][0]["user_cpu_hz"], user_cpu)
    rows = []
    for row, rec in zip(result["slot_rows"], result["slot_records"]):
        owner = np.asarray(rec["assignment"])
        delay = np.asarray(rec["task_delay_s"])
        remote = owner > 0
        e = np.asarray(rec["suav_energy_j"])
        rows.append({
            "slot": row["slot"], "cost": row["ud_total_cost"], "delay": row["mean_task_delay_s"],
            "ud_energy": row["ud_total_energy_j"], "suav_energy": row["suav_mean_energy_j"],
            "suav_energy_each": e.tolist(), "max_suav_energy": float(e.max()),
            "remote_deadline_violations": int(np.sum(delay[remote] > 1 + 1e-8)),
            "local_deadline_misses": int(np.sum(delay[~remote] > 1 + 1e-8)),
            "max_remote_delay": float(delay[remote].max()) if remote.any() else 0.0,
            "wall_s": row["wall_seconds"], "min_sep": row["minimum_path_separation_m"],
            "offloaded": int(remote.sum()), "q": rec["server_xy"], "q_next": rec["next_server_xy"],
            "hungarian_calls": row["hungarian_calls"], "matching_infeasible": row["matching_infeasible"],
            "energy_repair_failed": row["energy_repair_failed"],
            "energy_repair_reassignments": row["energy_repair_reassignments"],
            "uniform_decoder_fallbacks": row["uniform_decoder_fallbacks"],
            "true_resource_decodes": row["true_resource_decodes"], "motion_mode": row["selected_motion_mode"],
            "ud_local_energy": row["ud_local_energy_j"], "ud_radio_energy": row["ud_radio_energy_j"],
        })
    out = {**CLASSIFICATION, "method": "OCM-v1", "seed": seed, "cond": cond, "overrides": overrides,
           "spec": spec, "engine_sha256": result["summary"]["source_sha256"], "episode_wall_s": wall,
           "trace_identical_to_replica": bool(trace_identical), "rows": rows, "summary": result["summary"],
           "error": None}
    if decoder_replay:
        out["decoder_replay"] = decoder_replay_episode(result["slot_records"], spec)
    if keep_records:
        out["records"] = [{k: v for k, v in r.items() if k != "master_trace"} for r in result["slot_records"]]
    return out


def decoder_replay_episode(records, spec) -> dict:
    """A6: replay three allocations on each selected OCM-v1 server group (same assignment)."""
    engine = load_engine()
    heights = np.array([300., 100., 100., 100., 100.])
    bw = np.array([10., 5., 5., 5., 5.]) * 1e6
    cpu = np.array([30., *([spec["suav_cpu_ghz"]] * 4)]) * 1e9
    lam = spec["ocm_energy_score_weight"]
    acc = {k: 0.0 for k in ("C_uniform", "C_perron", "C_full", "E_uniform", "E_perron", "E_full",
                            "S_uniform", "S_perron", "S_full", "D_uniform", "D_perron", "D_full")}
    cnt = {"groups": 0, "sqrt_direct": 0, "bisection": 0, "uniform_fallback": 0, "perron_only_infeasible_flag": 0,
           "uniform_deadline_infeasible": 0, "max_share_mismatch": 0.0, "alpha_sum": 0.0, "alpha_n": 0,
           "perron_max_norm_delay": 0.0}
    for rec in records:
        owner = np.asarray(rec["assignment"])
        data = np.asarray(rec["data_bits"])
        cycles = data * np.asarray(rec["cycles_per_bit"])
        ucpu = np.asarray(rec["user_cpu_hz"])
        rates = engine.channel_rates(np.asarray(rec["user_xy"]), np.asarray(rec["server_xy"]), heights, bw, spec["carrier_hz"])
        a_all = cycles[None, :] / cpu[:, None]
        b_all = data[None, :] / rates
        ld = cycles / ucpu
        le = 1e-28 * ucpu ** 2 * cycles
        lc = .7 * ld + .3 * le
        C0, E0 = max(lc.sum(), 1e-12), max(le.sum(), 1e-12)
        rec_cpu = np.asarray(rec["cpu_share"])
        rec_bw = np.asarray(rec["bandwidth_share"])
        for s in range(5):
            ids = np.flatnonzero(owner == s + 1)
            k = len(ids)
            if not k:
                continue
            cnt["groups"] += 1
            a, b = a_all[s, ids], b_all[s, ids]
            sc = lambda C, E: (1 - lam) * C / C0 + lam * E / E0
            # (i) uniform
            ud = k * (a + b)
            ue = .1 * k * b
            Cu, Eu = float((.7 * ud + .3 * ue).sum()), float(ue.sum())
            if ud.max() > spec["deadline_s"] + 1e-12:
                cnt["uniform_deadline_infeasible"] += 1
            # (ii) Perron only
            rp = engine.decode_resources(a, b, spec["deadline_s"], improve_cost=False)
            if not rp["feasible"]:
                cnt["perron_only_infeasible_flag"] += 1
            Ep = .1 * float(rp["radio_delay"].sum())
            Cp = .7 * float(rp["delay"].sum()) + .3 * Ep
            cnt["perron_max_norm_delay"] = max(cnt["perron_max_norm_delay"], float(rp["delay"].max()))
            # (iii) full decoder incl. uniform fallback (exact_plan rule)
            rf = engine.decode_resources(a, b, spec["deadline_s"])
            zs, ws = np.sqrt(a) / np.sqrt(a).sum(), np.sqrt(b) / np.sqrt(b).sum()
            if np.all(a / zs + b / ws <= spec["deadline_s"] + 1e-12):
                cnt["sqrt_direct"] += 1
            else:
                cnt["bisection"] += 1
                # recover alpha from the returned cpu share (convex combination of z^P and z*)
                zp = rp["cpu"]
                den = zs - zp
                j = int(np.argmax(np.abs(den)))
                if abs(den[j]) > 1e-15:
                    cnt["alpha_sum"] += float((rf["cpu"][j] - zp[j]) / den[j])
                    cnt["alpha_n"] += 1
            Ef = .1 * float(rf["radio_delay"].sum())
            Cf = .7 * float(rf["delay"].sum()) + .3 * Ef
            z, w, dly = rf["cpu"], rf["bandwidth"], rf["delay"]
            if np.max(ud) <= spec["deadline_s"] + 1e-10 and sc(Cf, Ef) > sc(Cu, Eu) + 1e-12:
                cnt["uniform_fallback"] += 1
                Cf, Ef, z, w, dly = Cu, Eu, np.full(k, 1 / k), np.full(k, 1 / k), ud
            cnt["max_share_mismatch"] = max(cnt["max_share_mismatch"], float(np.max(np.abs(z - rec_cpu[ids]))),
                                            float(np.max(np.abs(w - rec_bw[ids]))))
            for tag, C, E, D in (("uniform", Cu, Eu, ud.sum()), ("perron", Cp, Ep, rp["delay"].sum()),
                                 ("full", Cf, Ef, dly.sum())):
                acc["C_" + tag] += C
                acc["E_" + tag] += E
                acc["S_" + tag] += sc(C, E)
                acc["D_" + tag] += float(D)
    return {**acc, **cnt}


# ---------------------------------------------------------------------------
# Clean-room OJTRTA and He et al. structural baselines (EO, ERA, FLP, OCQ)
# ---------------------------------------------------------------------------
def reference_config(cpu_ghz: float, V: float = 100.0, split=(70.0, 150.0)):
    from clean_room_ojtrta.config import OJTRTAConfig
    if sha256(REFERENCE_CONFIG) != EXPECTED_REFERENCE_CONFIG_SHA256:
        raise RuntimeError("reference config hash mismatch")
    cfg = OJTRTAConfig.from_dict(json.loads(REFERENCE_CONFIG.read_text()))
    energy = dataclasses.replace(cfg.energy, lyapunov_v=float(V), compute_budget_j=(float(split[0]),) * 4,
                                 propulsion_budget_j=(float(split[1]),) * 4)
    return dataclasses.replace(cfg, execution_mode="sameclass_development", suav_cpu_hz=float(cpu_ghz) * 1e9,
                               energy=energy)


def _equal_allocation(task, assignment, server_cpu_hz, rates, kappa, enforce=True):
    from clean_room_ojtrta.equations import local_delay_s, local_energy_j, remote_delay_s, remote_ud_energy_j
    from clean_room_ojtrta.models import ResourceAllocation
    assignment = np.asarray(assignment, dtype=np.int64)
    cpu_share = np.zeros(task.users)
    bw_share = np.zeros(task.users)
    for server in range(len(server_cpu_hz)):
        ids = np.flatnonzero(assignment == server + 1)
        if len(ids):
            cpu_share[ids] = 1.0 / len(ids)
            bw_share[ids] = 1.0 / len(ids)
    delay = local_delay_s(task)
    energy = local_energy_j(task, kappa)
    remote = assignment > 0
    if remote.any():
        delay[remote] = remote_delay_s(task, assignment, cpu_share, bw_share, server_cpu_hz, rates)[remote]
        energy[remote] = remote_ud_energy_j(task, assignment, bw_share, rates)[remote]
    feasible = bool(np.all(np.isfinite(delay)) and (not enforce or np.all(delay[remote] <= task.deadline_s[remote] + 1e-10)))
    return ResourceAllocation(assignment.copy(), cpu_share, bw_share, delay, energy, feasible, 0.0, 0.0)


def _kkt_allocation(task, assignment, server_cpu_hz, rates, kappa, enforce=True):
    from clean_room_ojtrta.resource_allocation import allocate_resources
    return allocate_resources(task, assignment, server_cpu_hz, rates, kappa, enforce_all_remote_deadlines=enforce)


def generic_best_response(task, rates, server_cpu_hz, kappa, queues, V, varpi, rng, *, allocator, owners,
                          initial, lexicographic_violations, max_sweeps=200, tol=1e-12):
    """Sequential best response (same tie rules as clean-room game.py) with a pluggable allocator.

    No exact-potential assertion is made: equal sharing (ERA) and forced offloading with
    deadline-violation ordering (EO) are not shown to be exact potential games.  Non-convergence
    within ``max_sweeps`` is logged, not hidden.
    """
    from clean_room_ojtrta.game import user_utility
    from clean_room_ojtrta.models import Stage1Decision
    assignment = np.asarray(initial, dtype=np.int64).copy()
    enforce = not lexicographic_violations

    def viol(alloc):
        r = alloc.assignment > 0
        return int(np.sum(alloc.task_delay_s[r] > task.deadline_s[r] + 1e-10)) if lexicographic_violations else 0

    current = allocator(task, assignment, server_cpu_hz, rates, kappa, enforce)
    if not lexicographic_violations and not current.feasible:
        raise ArithmeticError("initial profile infeasible")
    accepted, converged, sweeps = 0, False, 0
    for sweep in range(max_sweeps):
        sweeps = sweep + 1
        changed = False
        for user in range(task.users):
            cur_u = user_utility(task, current, user, queues.compute_j, V, varpi)
            cur_v = viol(current)
            cands = []
            for owner in owners:
                trial_a = assignment.copy()
                trial_a[user] = owner
                trial = allocator(task, trial_a, server_cpu_hz, rates, kappa, enforce)
                if trial.feasible:
                    cands.append((viol(trial), user_utility(task, trial, user, queues.compute_j, V, varpi), owner, trial))
            if not cands:
                continue
            best_v = min(c[0] for c in cands)
            pool = [c for c in cands if c[0] == best_v]
            best_u = min(c[1] for c in pool)
            best = [c for c in pool if abs(c[1] - best_u) <= tol]
            same = [c for c in best if c[2] == assignment[user]]
            chosen = same[0] if same else best[int(rng.integers(len(best)))]
            if chosen[0] < cur_v or (chosen[0] == cur_v and chosen[1] < cur_u - tol):
                assignment[user] = chosen[2]
                current = chosen[3]
                accepted += 1
                changed = True
        if not changed:
            converged = True
            break
    return Stage1Decision(resources=current, converged=converged, sweeps=sweeps, potential_trace=(), accepted_moves=accepted)


class MethodSolver:
    """Clean-room OJTRTA slot chronology with He et al. Section VI-A-3 structural variants."""

    METHODS = ("OJTRTA", "EO", "ERA", "FLP", "OCQ")

    def __init__(self, cfg, method: str):
        from clean_room_ojtrta.solver import OJTRTASolver
        from scaled_trajectory import ScaledSCATrajectorySolver
        if sha256(SCALED_TRAJECTORY) != EXPECTED_SCALED_SHA256:
            raise RuntimeError("scaled trajectory hash mismatch")
        if method not in self.METHODS:
            raise ValueError(method)
        self.method = method
        self.cfg = cfg
        self.base = OJTRTASolver(cfg)
        self.base.trajectory = ScaledSCATrajectorySolver(cfg)

    def solve_slot(self, state, task, game_rng, snapshot):
        from clean_room_ojtrta.equations import (local_delay_s, local_energy_j, minimum_synchronized_separation,
                                                 propulsion_energy_j, rates_from_fixed_phi, remote_delay_s,
                                                 remote_ud_energy_j, suav_compute_energy_j, update_virtual_queues)
        from clean_room_ojtrta.models import NetworkState, Stage2Decision, VirtualQueues
        cfg, m = self.cfg, self.method
        start = time.perf_counter()
        cpu = self.base.server_cpu_hz
        rates = snapshot.full_band_rates_bps
        queues = VirtualQueues(np.zeros(4), np.zeros(4)) if m == "OCQ" else state.queues
        V = cfg.energy.lyapunov_v
        if m in ("OJTRTA", "FLP", "OCQ"):
            stage1 = self.base.game.solve(task, rates, cpu, cfg.local_kappa, queues, V, cfg.suav_energy_per_cycle_j, game_rng)
        elif m == "ERA":
            stage1 = generic_best_response(task, rates, cpu, cfg.local_kappa, queues, V, cfg.suav_energy_per_cycle_j,
                                           game_rng, allocator=_equal_allocation, owners=range(6),
                                           initial=np.zeros(task.users), lexicographic_violations=False)
        else:  # EO: local execution prohibited
            init = 1 + np.argmax(rates, axis=0)
            stage1 = generic_best_response(task, rates, cpu, cfg.local_kappa, queues, V, cfg.suav_energy_per_cycle_j,
                                           game_rng, allocator=_kkt_allocation, owners=range(1, 6), initial=init,
                                           lexicographic_violations=True)
        if m == "FLP":
            stage2 = Stage2Decision(next_suav_xy=state.suav_xy.copy(), success=True, iterations=0, objective_trace=(),
                                    maximum_speed_mps=0.0, minimum_separation_m=minimum_synchronized_separation(state.suav_xy, state.suav_xy),
                                    message="FLP: fixed initial deployment (no Stage 2)")
        else:
            stage2 = self.base.trajectory.solve(task, state.suav_xy, stage1, snapshot.phi_suav_m2, queues)
        final_rates = rates.copy()
        final_rates[1:] = rates_from_fixed_phi(snapshot.phi_suav_m2, stage2.next_suav_xy, task.user_xy,
                                               cfg.suav_height_m, cfg.suav_bandwidth_hz)
        res = stage1.resources
        assignment = res.assignment
        delay = local_delay_s(task)
        ud_energy = local_energy_j(task, cfg.local_kappa)
        remote = assignment > 0
        if remote.any():
            delay[remote] = remote_delay_s(task, assignment, res.cpu_share, res.bandwidth_share, cpu, final_rates)[remote]
            ud_energy[remote] = remote_ud_energy_j(task, assignment, res.bandwidth_share, final_rates)[remote]
        compute_e = suav_compute_energy_j(task, assignment, 4, cfg.suav_energy_per_cycle_j)
        prop_e = propulsion_energy_j(state.suav_xy, stage2.next_suav_xy, cfg.propulsion)
        if m == "OCQ":
            new_q = VirtualQueues(np.zeros(4), np.zeros(4))
        else:
            new_q = update_virtual_queues(state.queues, compute_e, prop_e, np.asarray(cfg.energy.compute_budget_j),
                                          np.asarray(cfg.energy.propulsion_budget_j))
        nxt = NetworkState(state.luav_xy.copy(), stage2.next_suav_xy.copy(), new_q, state.slot + 1)
        wall = time.perf_counter() - start
        return dict(assignment=assignment, delay=delay, ud_energy=ud_energy, compute_e=compute_e, prop_e=prop_e,
                    next_state=nxt, stage1=stage1, stage2=stage2, wall=wall,
                    min_sep=float(minimum_synchronized_separation(state.suav_xy, stage2.next_suav_xy)),
                    queues=new_q)


def mean_snapshot(task, state, cfg):
    from clean_room_ojtrta.equations import channel_snapshot_from_fading
    ones = np.ones((5, task.users))
    return channel_snapshot_from_fading(task, state.luav_xy, state.suav_xy, cfg.luav_height_m, cfg.suav_height_m,
                                        cfg.luav_bandwidth_hz, cfg.suav_bandwidth_hz, cfg.channel, ones, ones)


def _task_batch(cfg, tr, user_cpu):
    from clean_room_ojtrta.models import TaskBatch
    n = len(tr["data_bits"])
    return TaskBatch(np.asarray(tr["data_bits"]), np.asarray(tr["cycles_per_bit"]), np.full(n, cfg.deadline_s),
                     np.asarray(user_cpu), np.asarray(tr["user_xy"]), np.full(n, cfg.gamma_time),
                     np.full(n, cfg.gamma_energy), np.full(n, cfg.channel.tx_power_w))


def run_reference_episode(method: str, seed: int, cond: dict, V: float = 100.0, split=(70.0, 150.0),
                          channel: str = "mean", slots: int = 100, keep_records: bool = False) -> dict:
    """Clean-room OJTRTA / baseline episode on the identical exogenous trace used by OCM-v1."""
    from clean_room_ojtrta.equations import channel_snapshot_from_fading, draw_fading
    from clean_room_ojtrta.models import NetworkState, VirtualQueues
    check_seed(seed)
    cfg = reference_config(cond["suav_cpu_ghz"], V, split)
    solver = MethodSolver(cfg, method)
    trace, user_cpu = make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    state = NetworkState(np.asarray(cfg.luav_xy), np.asarray(cfg.suav_initial_xy), VirtualQueues(np.zeros(4), np.zeros(4)))
    game_rng = np.random.default_rng(seed ^ 0x6D5544)
    fading_rng = np.random.default_rng(seed ^ 0x0A771A)
    rows, records, error = [], [], None
    t0 = time.perf_counter()
    for i, tr in enumerate(trace):
        task = _task_batch(cfg, tr, user_cpu)
        try:
            if channel == "mean":
                snap = mean_snapshot(task, state, cfg)
            else:
                h_los, h_nlos = draw_fading(5, task.users, cfg.channel, fading_rng)
                snap = channel_snapshot_from_fading(task, state.luav_xy, state.suav_xy, cfg.luav_height_m,
                                                    cfg.suav_height_m, cfg.luav_bandwidth_hz, cfg.suav_bandwidth_hz,
                                                    cfg.channel, h_los, h_nlos)
            x = solver.solve_slot(state, task, game_rng, snap)
        except Exception as e:
            error = {"slot": i, "type": type(e).__name__, "message": str(e)[:500], "traceback": traceback.format_exc()[-3000:]}
            break
        remote = x["assignment"] > 0
        e = x["compute_e"] + x["prop_e"]
        rows.append({
            "slot": i, "cost": float(np.sum(.7 * x["delay"] + .3 * x["ud_energy"])), "delay": float(np.mean(x["delay"])),
            "ud_energy": float(np.sum(x["ud_energy"])), "suav_energy": float(np.mean(e)), "suav_energy_each": e.tolist(),
            "max_suav_energy": float(e.max()),
            "remote_deadline_violations": int(np.sum(x["delay"][remote] > 1 + 1e-8)),
            "local_deadline_misses": int(np.sum(x["delay"][~remote] > 1 + 1e-8)),
            "max_remote_delay": float(x["delay"][remote].max()) if remote.any() else 0.0,
            "wall_s": x["wall"], "min_sep": x["min_sep"], "offloaded": int(remote.sum()),
            "q": state.suav_xy.tolist(), "q_next": x["next_state"].suav_xy.tolist(),
            "sca_stop": x["stage2"].message, "sca_iterations": x["stage2"].iterations,
            "stage1_sweeps": x["stage1"].sweeps, "stage1_converged": bool(x["stage1"].converged),
            "queue_compute": x["queues"].compute_j.tolist(), "queue_propulsion": x["queues"].propulsion_j.tolist(),
            "ud_local_energy": float(np.sum(x["ud_energy"][~remote])), "ud_radio_energy": float(np.sum(x["ud_energy"][remote])),
        })
        if keep_records:
            records.append({"assignment": x["assignment"].tolist(), "delay": x["delay"].tolist(),
                            "ud_energy": x["ud_energy"].tolist(), "user_xy": tr["user_xy"].tolist()})
        state = x["next_state"]
    out = {**CLASSIFICATION, "method": method, "seed": seed, "cond": cond, "V": V, "split": list(split),
           "channel": channel, "rows": rows, "completed_slots": len(rows), "requested_slots": slots, "error": error,
           "episode_wall_s": time.perf_counter() - t0}
    if keep_records:
        out["records"] = records
    return out


# ---------------------------------------------------------------------------
# Stage 4: OCM-v1 through the hash-locked observation adapter (fading channel)
# ---------------------------------------------------------------------------
def make_ocm_adapter(users, slots, seed, cond):
    from clean_room_ojtrta.frozen_ocm_adapter import FrozenOCMAdapter
    engine = load_engine()
    adapter = object.__new__(FrozenOCMAdapter)
    adapter.module = engine
    adapter.source_path = ENGINE_PATH
    adapter.spec = engine.canonical_spec({
        "architecture": "ocm_v1", "users": int(users), "slots": int(slots), "seed": int(seed),
        "case_id": "wave1_shared_observation_adapter", "split": "development",
        "data_min_mbit": float(cond["data_min_mbit"]), "data_max_mbit": float(cond["data_max_mbit"]),
        "suav_cpu_ghz": float(cond["suav_cpu_ghz"]), "carrier_hz": 2e9, "population": 8, "generations": 6,
        "ocm_motion_speed_mps": 10.0, "ocm_energy_score_weight": 0.35, "ocm_energy_repair_rounds": 3,
        "energy_budget_j": 220.0, "deadline_s": 1.0, "max_speed_mps": 25.0, "minimum_separation_m": 10.0})
    return adapter


def run_ocm_adapter_episode(seed: int, cond: dict, channel: str = "nakagami", slots: int = 100) -> dict:
    from clean_room_ojtrta.equations import channel_snapshot_from_fading, draw_fading
    check_seed(seed)
    cfg = reference_config(cond["suav_cpu_ghz"])
    adapter = make_ocm_adapter(cond["users"], slots, seed, cond)
    trace, user_cpu = make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    fading_rng = np.random.default_rng(seed ^ 0x0A771A)
    ocm_rng = np.random.default_rng(seed ^ 0x6E372A91)
    server_xy = np.vstack((np.asarray(cfg.luav_xy), np.asarray(cfg.suav_initial_xy)))
    rows, error = [], None
    t0 = time.perf_counter()
    for i, tr in enumerate(trace):
        task = _task_batch(cfg, tr, user_cpu)
        try:
            if channel == "mean":
                h_los = h_nlos = np.ones((5, task.users))
            else:
                h_los, h_nlos = draw_fading(5, task.users, cfg.channel, fading_rng)
            snap = channel_snapshot_from_fading(task, server_xy[0], server_xy[1:], cfg.luav_height_m, cfg.suav_height_m,
                                                cfg.luav_bandwidth_hz, cfg.suav_bandwidth_hz, cfg.channel, h_los, h_nlos)
            x = adapter.solve_slot(task, tr["velocity"], server_xy, snap.full_band_rates_bps, ocm_rng)
        except Exception as e:
            error = {"slot": i, "type": type(e).__name__, "message": str(e)[:500], "traceback": traceback.format_exc()[-3000:]}
            break
        owner = x["assignment"]
        remote = owner > 0
        e = np.asarray(x["suav_energy"])
        d = x["controller_diagnostics"]
        rows.append({
            "slot": i, "cost": x["cost"], "delay": float(np.mean(x["delay"])), "ud_energy": float(np.sum(x["ud_energy"])),
            "suav_energy": float(e.mean()), "suav_energy_each": e.tolist(), "max_suav_energy": float(e.max()),
            "remote_deadline_violations": int(np.sum(x["delay"][remote] > 1 + 1e-8)),
            "local_deadline_misses": int(np.sum(x["delay"][~remote] > 1 + 1e-8)),
            "max_remote_delay": float(x["delay"][remote].max()) if remote.any() else 0.0,
            "wall_s": x["controller_wall_s"], "min_sep": x["path_separation_m"], "offloaded": int(remote.sum()),
            "q": server_xy.tolist(), "q_next": x["next_xy"].tolist(),
            "hungarian_calls": d["hungarian_calls"], "matching_infeasible": d["matching_infeasible"],
            "energy_repair_failed": d["energy_repair_failed"], "uniform_decoder_fallbacks": d["uniform_decoder_fallbacks"],
            "energy_repair_reassignments": d["energy_repair_reassignments"],
        })
        server_xy = x["next_xy"]
    return {**CLASSIFICATION, "method": "OCM-v1", "seed": seed, "cond": cond, "channel": channel, "rows": rows,
            "completed_slots": len(rows), "requested_slots": slots, "error": error,
            "episode_wall_s": time.perf_counter() - t0, "adapter": "FrozenOCMAdapter.solve_slot (unmodified), engine hash-checked"}


# ---------------------------------------------------------------------------
# Episode metrics
# ---------------------------------------------------------------------------
METRICS = ("ud_total_cost", "mean_task_delay_s", "ud_cumulative_energy_j", "suav_mean_energy_j")


def episode_metrics(rows, horizon=None) -> dict:
    r = rows[:horizon] if horizon else rows
    each = np.array([x["suav_energy_each"] for x in r])
    walls = np.array([x["wall_s"] for x in r])
    serial = walls + np.array([x["max_remote_delay"] for x in r])
    return {
        "ud_total_cost": float(np.mean([x["cost"] for x in r])),
        "mean_task_delay_s": float(np.mean([x["delay"] for x in r])),
        "ud_cumulative_energy_j": float(np.sum([x["ud_energy"] for x in r])),
        "suav_mean_energy_j": float(np.mean([x["suav_energy"] for x in r])),
        "remote_deadline_violations": int(sum(x["remote_deadline_violations"] for x in r)),
        "local_deadline_misses": int(sum(x["local_deadline_misses"] for x in r)),
        "max_per_slot_suav_energy_j": float(each.max()),
        "worst_suav_time_mean_energy_j": float(each.mean(axis=0).max()),
        "min_continuous_separation_m": float(min(x["min_sep"] for x in r)),
        "wall_mean_s": float(walls.mean()), "wall_p95_s": float(np.quantile(walls, .95)), "wall_max_s": float(walls.max()),
        "serial_overruns": int(np.sum(serial > 1.0)), "serial_max_s": float(serial.max()),
        "offload_fraction_mean": float(np.mean([x["offloaded"] for x in r])),
        "slots": len(r),
    }
