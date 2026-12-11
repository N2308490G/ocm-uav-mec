"""Wave 2 runners: OCM-v2 episodes, OCM-v1 tight-deadline episodes, EO/OCQ safe-fallback reruns.

Reuses Wave 1 library functions read-only (make_trace, load_engine, reference_config, MethodSolver,
episode_metrics). Writes outputs only under results/.
Classification: sameclass_development_non_author_equivalent; formal_eligible=0/60; formal_confirmed=0/60.
OCM-v2 is an isolated prototype; OCM-v1 (engine.py) is unchanged.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import wave1 as W  # noqa: E402  (read-only import; sets CPU hygiene)
import ocm_v2 as V2  # noqa: E402

import dataclasses
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OUT2 = Path(HERE).parent
WAVE1 = W.OUT
CLASS2 = {**W.CLASSIFICATION, "algorithm_status": "OCM-v2 isolated development prototype (not the locked paper algorithm)"}
SERVER0 = np.array([[500., 500.], [100., 100.], [100., 900.], [900., 900.], [900., 100.]])


def _spec(engine, cond, seed, deadline=1.0, motion=10.0, slots=100):
    return engine.canonical_spec(dict(users=int(cond["users"]), slots=slots, seed=int(seed), case_id="wave2",
                                      split="development", data_min_mbit=float(cond["data_min_mbit"]),
                                      data_max_mbit=float(cond["data_max_mbit"]), suav_cpu_ghz=float(cond["suav_cpu_ghz"]),
                                      deadline_s=float(deadline), ocm_motion_speed_mps=float(motion)))


def run_v2_episode(seed, cond, options=None, channel="mean", deadline=1.0, motion=10.0, slots=100, keep_records=False):
    from clean_room_ojtrta.equations import channel_snapshot_from_fading, draw_fading
    W.check_seed(seed)
    engine = W.load_engine()
    spec = _spec(engine, cond, seed, deadline, motion, slots)
    trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    cfg = W.reference_config(cond["suav_cpu_ghz"]) if channel != "mean" else None
    fading_rng = np.random.default_rng(seed ^ 0x0A771A)
    server_xy = SERVER0.copy()
    rows, records, error = [], [], None
    totals = {k: 0 for k in V2.COUNTERS}
    t0 = time.perf_counter()
    for i, tr in enumerate(trace):
        data = tr["data_bits"]
        cycles = data * tr["cycles_per_bit"]
        try:
            rates = None
            if channel != "mean":
                task = W._task_batch(cfg, tr, user_cpu)
                h_los, h_nlos = draw_fading(5, task.users, cfg.channel, fading_rng)
                snap = channel_snapshot_from_fading(task, server_xy[0], server_xy[1:], cfg.luav_height_m, cfg.suav_height_m,
                                                    cfg.luav_bandwidth_hz, cfg.suav_bandwidth_hz, cfg.channel, h_los, h_nlos)
                rates = snap.full_band_rates_bps
            x = V2.solve_slot(engine, spec, tr["user_xy"], tr["velocity"], server_xy, data, cycles, user_cpu, rates, options)
        except Exception as e:
            error = {"slot": i, "type": type(e).__name__, "message": str(e)[:500], "traceback": traceback.format_exc()[-3000:]}
            break
        p = x["plan"]
        owner = p["owner"]
        remote = owner > 0
        T = float(deadline)
        for k, v in x["counters"].items():
            if k in totals:
                totals[k] += v
        rows.append({"slot": i, "cost": p["cost"], "delay": float(np.mean(p["delay"])), "ud_energy": float(np.sum(p["ud_energy"])),
                     "suav_energy": float(np.mean(p["suav_energy"])), "suav_energy_each": p["suav_energy"].tolist(),
                     "max_suav_energy": float(p["suav_energy"].max()),
                     "remote_deadline_violations": int(np.sum(p["delay"][remote] > T + 1e-8)),
                     "local_deadline_misses": int(np.sum(p["delay"][~remote] > T + 1e-8)),
                     "max_remote_delay": float(p["delay"][remote].max()) if remote.any() else 0.0,
                     "share_sum_max": float(max([p["cpu_share"][owner == s + 1].sum() for s in range(5)] +
                                                [p["bandwidth_share"][owner == s + 1].sum() for s in range(5)])),
                     "wall_s": x["wall"], "min_sep": x["path_distance"], "max_step_m": x["max_step_m"],
                     "offloaded": int(remote.sum()), "score": p["score"], "q": server_xy.tolist(), "q_next": x["next_xy"].tolist(),
                     **{k: x["counters"][k] for k in V2.COUNTERS}})
        if keep_records:
            records.append({"assignment": owner.tolist(), "delay": p["delay"].tolist(), "user_xy": tr["user_xy"].tolist()})
        server_xy = x["next_xy"]
    out = {**CLASS2, "method": "OCM-v2", "seed": seed, "cond": cond, "options": options or {}, "channel": channel,
           "deadline": deadline, "motion": motion, "rows": rows, "completed_slots": len(rows), "requested_slots": slots,
           "error": error, "episode_wall_s": time.perf_counter() - t0, "counter_totals": totals,
           "ocm_v2_sha256": W.sha256(Path(V2.__file__))}
    if keep_records:
        out["records"] = records
    return out


def run_v1_episode(seed, cond, deadline=1.0, slots=100):
    """Unmodified OCM-v1 (engine.run_episode) with a deadline override; rows judged against the same T."""
    W.check_seed(seed)
    engine = W.load_engine()
    spec = _spec(engine, cond, seed, deadline, 10.0, slots)
    t0 = time.perf_counter()
    res = engine.run_episode(spec)
    T = float(deadline)
    rows = []
    for row, rec in zip(res["slot_rows"], res["slot_records"]):
        owner = np.asarray(rec["assignment"])
        delay = np.asarray(rec["task_delay_s"])
        remote = owner > 0
        e = np.asarray(rec["suav_energy_j"])
        rows.append({"slot": row["slot"], "cost": row["ud_total_cost"], "delay": row["mean_task_delay_s"],
                     "ud_energy": row["ud_total_energy_j"], "suav_energy": row["suav_mean_energy_j"], "suav_energy_each": e.tolist(),
                     "max_suav_energy": float(e.max()), "remote_deadline_violations": int(np.sum(delay[remote] > T + 1e-8)),
                     "local_deadline_misses": int(np.sum(delay[~remote] > T + 1e-8)),
                     "max_remote_delay": float(delay[remote].max()) if remote.any() else 0.0, "wall_s": row["wall_seconds"],
                     "min_sep": row["minimum_path_separation_m"], "offloaded": int(remote.sum()),
                     "score": row["selected_internal_score"], "hungarian_calls": row["hungarian_calls"],
                     "uniform_deadline_edges_rejected": row["uniform_deadline_edges_rejected"],
                     "matching_infeasible": row["matching_infeasible"], "energy_repair_failed": row["energy_repair_failed"]})
    return {**W.CLASSIFICATION, "method": "OCM-v1", "seed": seed, "cond": cond, "deadline": deadline, "rows": rows,
            "completed_slots": len(rows), "requested_slots": slots, "error": None, "episode_wall_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Track 2B: transparent continuous-separation fallback wrapper (scaled_trajectory.py untouched)
# ---------------------------------------------------------------------------
class SafeFallbackSCATrajectorySolver:
    """Runs the exact ScaledSCATrajectorySolver.  Only if it raises the final continuous-separation
    post-check, re-runs it with the SCA outer-iteration cap reduced (k = 1, 2, ...) and keeps the last
    iterate that passes every post-check; if even k = 1 fails, hovers.  The unsafe endpoint-only and
    continuous minimum separations of the rejected trajectory are recorded."""

    MESSAGE = "final trajectory violates continuous separation"

    def __init__(self, cfg):
        import scaled_trajectory as ST
        self.ST = ST
        self.cfg = cfg
        self.inner = ST.ScaledSCATrajectorySolver(cfg)
        self.events = []

    def solve(self, task, current_suav_xy, stage1, phi, queues):
        ST = self.ST
        try:
            return self.inner.solve(task, current_suav_xy, stage1, phi, queues)
        except ST.TrajectorySolveError as exc:
            if str(exc) != self.MESSAGE:
                raise
        # Record the rejected trajectory: re-run with a recording wrapper around the module's
        # separation function (returns the identical value; instrumentation only).
        captured = {}
        original = ST.minimum_synchronized_separation

        def recorder(cur, nxt):
            val = original(cur, nxt)
            captured["q_final"], captured["continuous"] = np.asarray(nxt).copy(), float(val)
            return val
        ST.minimum_synchronized_separation = recorder
        try:
            try:
                self.inner.solve(task, current_suav_xy, stage1, phi, queues)
            except ST.TrajectorySolveError:
                pass
        finally:
            ST.minimum_synchronized_separation = original
        cur = np.asarray(current_suav_xy, float)
        qf = captured.get("q_final")
        endpoint = (float(min(np.linalg.norm(qf[i] - qf[j]) for i in range(len(qf)) for j in range(i + 1, len(qf))))
                    if qf is not None else None)
        last_ok, k_ok = None, 0
        for k in range(1, self.cfg.sca_max_iterations + 1):
            solver_k = ST.ScaledSCATrajectorySolver(dataclasses.replace(self.cfg, sca_max_iterations=k))
            try:
                d = solver_k.solve(task, current_suav_xy, stage1, phi, queues)
            except ST.TrajectorySolveError:
                break
            last_ok, k_ok = d, k
            if d.iterations < k:      # converged before the cap: later k give the same (unsafe) result path
                break
        from clean_room_ojtrta.models import Stage2Decision
        if last_ok is None:
            last_ok = Stage2Decision(next_suav_xy=cur.copy(), success=True, iterations=0, objective_trace=(),
                                     maximum_speed_mps=0.0, minimum_separation_m=ST.minimum_synchronized_separation(cur, cur),
                                     message="SAFE-FALLBACK: hover (iterate 1 already unsafe)")
            mode = "hover"
        else:
            last_ok = dataclasses.replace(last_ok, message=f"SAFE-FALLBACK: retained SCA iterate {k_ok}")
            mode = f"iterate_{k_ok}"
        self.events.append({"mode": mode, "unsafe_endpoint_min_sep_m": endpoint,
                            "unsafe_continuous_min_sep_m": captured.get("continuous")})
        return last_ok


def run_reference_fallback_episode(method, seed, cond, slots=100):
    from clean_room_ojtrta.models import NetworkState, VirtualQueues
    W.check_seed(seed)
    cfg = W.reference_config(cond["suav_cpu_ghz"])
    solver = W.MethodSolver(cfg, method)
    fb = SafeFallbackSCATrajectorySolver(cfg)
    solver.base.trajectory = fb
    trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    state = NetworkState(np.asarray(cfg.luav_xy), np.asarray(cfg.suav_initial_xy), VirtualQueues(np.zeros(4), np.zeros(4)))
    game_rng = np.random.default_rng(seed ^ 0x6D5544)
    rows, error = [], None
    t0 = time.perf_counter()
    for i, tr in enumerate(trace):
        task = W._task_batch(cfg, tr, user_cpu)
        n_ev = len(fb.events)
        try:
            x = solver.solve_slot(state, task, game_rng, W.mean_snapshot(task, state, cfg))
        except Exception as e:
            error = {"slot": i, "type": type(e).__name__, "message": str(e)[:500], "traceback": traceback.format_exc()[-3000:]}
            break
        remote = x["assignment"] > 0
        e = x["compute_e"] + x["prop_e"]
        ev = fb.events[n_ev:]
        rows.append({"slot": i, "cost": float(np.sum(.7 * x["delay"] + .3 * x["ud_energy"])), "delay": float(np.mean(x["delay"])),
                     "ud_energy": float(np.sum(x["ud_energy"])), "suav_energy": float(np.mean(e)), "suav_energy_each": e.tolist(),
                     "max_suav_energy": float(e.max()), "remote_deadline_violations": int(np.sum(x["delay"][remote] > 1 + 1e-8)),
                     "local_deadline_misses": int(np.sum(x["delay"][~remote] > 1 + 1e-8)),
                     "max_remote_delay": float(x["delay"][remote].max()) if remote.any() else 0.0, "wall_s": x["wall"],
                     "min_sep": x["min_sep"], "offloaded": int(remote.sum()), "q": state.suav_xy.tolist(),
                     "q_next": x["next_state"].suav_xy.tolist(), "sca_stop": x["stage2"].message,
                     "sca_iterations": x["stage2"].iterations, "stage1_sweeps": x["stage1"].sweeps,
                     "stage1_converged": bool(x["stage1"].converged), "sca_continuous_sep_fallbacks": len(ev),
                     "fallback_events": ev})
        state = x["next_state"]
    return {**W.CLASSIFICATION, "method": method, "seed": seed, "cond": cond, "V": 100.0, "split": [70.0, 150.0],
            "channel": "mean", "rows": rows, "completed_slots": len(rows), "requested_slots": slots, "error": error,
            "episode_wall_s": time.perf_counter() - t0, "trajectory": "SafeFallbackSCATrajectorySolver(ScaledSCATrajectorySolver)",
            "sca_continuous_sep_fallbacks": len(fb.events)}


# ---------------------------------------------------------------------------
# Job runner (own copy; writes only under OUT2)
# ---------------------------------------------------------------------------
def job_path(job):
    return OUT2 / job["stage_dir"] / "raw" / f"{job['tag']}.json.gz"


def execute(job):
    path = job_path(job)
    if path.exists():
        return job["tag"], "cached", 0.0
    t0 = time.perf_counter()
    try:
        k = job["kind"]
        if k == "v2":
            res = run_v2_episode(job["seed"], job["cond"], job.get("options"), job.get("channel", "mean"),
                                 job.get("deadline", 1.0), job.get("motion", 10.0), job.get("slots", 100), job.get("keep_records", False))
        elif k == "v1":
            res = run_v1_episode(job["seed"], job["cond"], job.get("deadline", 1.0), job.get("slots", 100))
        elif k == "ref_fallback":
            res = run_reference_fallback_episode(job["method"], job["seed"], job["cond"], job.get("slots", 100))
        else:
            raise ValueError(k)
        status = "complete" if not res.get("error") else "EPISODE_ERROR"
    except Exception as e:
        res = {**CLASS2, "error": {"type": type(e).__name__, "message": str(e)[:500], "traceback": traceback.format_exc()[-4000:]}, "rows": []}
        status = "JOB_EXCEPTION"
    res["job"] = job
    res["job_wall_s"] = time.perf_counter() - t0
    res["engine_sha256_at_end"] = W.sha256(W.ENGINE_PATH)
    W.atomic_json(path, res, gz=True)
    return job["tag"], status, res["job_wall_s"]


def run_jobs(jobs, workers, log, label):
    todo = [j for j in jobs if not job_path(j).exists()]
    stats = {"total": len(jobs), "cached": len(jobs) - len(todo), "complete": 0, "errors": [], "wall_s": 0.0}
    t0 = time.perf_counter()
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} START {label} jobs={len(jobs)} todo={len(todo)} workers={workers}\n")
        f.flush()
        if todo:
            todo.sort(key=lambda j: -(j["cond"]["users"] ** 2 * (8 if j["kind"] == "ref_fallback" else 1)))
            if workers == 1:
                results = (execute(j) for j in todo)
                for done, (tag, status, wall) in enumerate(results, 1):
                    if status == "complete":
                        stats["complete"] += 1
                    elif status != "cached":
                        stats["errors"].append((tag, status))
                    f.write(f"{time.strftime('%H:%M:%S')} [{done}/{len(todo)}] {tag} {status} {wall:.1f}s\n"); f.flush()
            else:
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
                    futs = {ex.submit(execute, j): j for j in todo}
                    for done, fut in enumerate(as_completed(futs), 1):
                        try:
                            tag, status, wall = fut.result()
                        except Exception as e:
                            tag, status, wall = futs[fut]["tag"], f"WORKER_FAILURE {e!r}", 0.0
                        if status == "complete":
                            stats["complete"] += 1
                        elif status != "cached":
                            stats["errors"].append((tag, status))
                        f.write(f"{time.strftime('%H:%M:%S')} [{done}/{len(todo)}] {tag} {status} {wall:.1f}s\n"); f.flush()
        stats["wall_s"] = time.perf_counter() - t0
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} END {label} {json.dumps(stats)}\n")
    return stats
