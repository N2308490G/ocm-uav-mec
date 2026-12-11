"""Wave 3 shared utilities: strict immutability, seed hygiene, and Track 3B/3C/3D runners.

Locked paper algorithm: OCM (ocm/engine.py, SHA-256 1c070d54...).
Classification: sameclass_development_non_author_equivalent, formal_eligible=0/60, formal_confirmed=0/60.
Holdout seeds 86111001-86111032 are strictly forbidden.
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

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, ".."))
OUT3 = os.path.join(PROJECT, "results")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import dataclasses
import hashlib
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import wave1 as W  # noqa: E402
import wave2 as X  # noqa: E402

OUT3_PATH = Path(OUT3)
PROJECT_PATH = Path(PROJECT)
TRAIN_SEEDS = range(76112001, 76112401)
VAL_SEEDS = range(76112401, 76112411)
DEV_SEEDS = list(range(76112501, 76112511))
HOLDOUT_SEEDS = range(86111001, 86111033)


def check_eval_seed(seed: int) -> None:
    s = int(seed)
    if s in HOLDOUT_SEEDS:
        raise ValueError(f"Holdout seed {s} is strictly forbidden")
    if s not in DEV_SEEDS:
        raise ValueError(f"Evaluation seed {s} must be in development seeds 76112501-76112510")


def check_train_seed(seed: int) -> None:
    s = int(seed)
    if s in HOLDOUT_SEEDS or s in DEV_SEEDS:
        raise ValueError(f"Training seed {s} overlaps eval/holdout seeds")
    if s not in TRAIN_SEEDS and s not in VAL_SEEDS:
        raise ValueError(f"Training/val seed {s} out of allowed disjoint range 76112001-76112410")


def snapshot_preexisting_hashes(exclude_dir: Path = OUT3_PATH) -> dict[str, str]:
    """Hash every pre-existing file outside the output directory."""
    hashes = {}
    ex_rel = exclude_dir.resolve()
    for p in sorted(PROJECT_PATH.rglob("*")):
        if not p.is_file():
            continue
        rp = p.resolve()
        try:
            rp.relative_to(ex_rel)
            continue
        except ValueError:
            pass
        if p.name == ".DS_Store" or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(PROJECT_PATH))
        hashes[rel] = W.sha256(p)
    return hashes


def verify_manifest(manifest_path: Path) -> dict:
    expected = json.loads(manifest_path.read_text())
    current = snapshot_preexisting_hashes()
    changed = [k for k, v in expected.items() if current.get(k) != v]
    missing = [k for k in expected if k not in current]
    added = [k for k in current if k not in expected]
    return {
        "checked_files": len(expected),
        "changed": changed,
        "missing": missing,
        "added_outside_wave3": added,
        "engine_sha256": W.sha256(W.ENGINE_PATH),
        "engine_ok": W.sha256(W.ENGINE_PATH) == W.EXPECTED_ENGINE_SHA256,
        "ok": (not changed) and (not missing) and (not added) and (W.sha256(W.ENGINE_PATH) == W.EXPECTED_ENGINE_SHA256),
    }


def rep6_conditions() -> dict[str, dict]:
    out = {}
    for m in (40, 60, 100):
        for mode in ("upper", "fixed"):
            c = {
                "users": m,
                "data_min_mbit": 0.2 if mode == "upper" else 1.0,
                "data_max_mbit": 1.0,
                "suav_cpu_ghz": 20.0,
            }
            out[W.cond_key(c)] = c
    return out


def run_ojtrta_deadline_episode(seed: int, cond: dict, deadline: float = 1.0, slots: int = 100) -> dict:
    """Clean-room OJTRTA at a custom deadline T_max, with transparent SafeFallbackSCATrajectorySolver."""
    from clean_room_ojtrta.models import NetworkState, VirtualQueues

    check_eval_seed(seed)
    cfg = W.reference_config(cond["suav_cpu_ghz"])
    cfg = dataclasses.replace(cfg, deadline_s=float(deadline))
    solver = W.MethodSolver(cfg, "OJTRTA")
    fb = X.SafeFallbackSCATrajectorySolver(cfg)
    solver.base.trajectory = fb
    trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    state = NetworkState(
        np.asarray(cfg.luav_xy),
        np.asarray(cfg.suav_initial_xy),
        VirtualQueues(np.zeros(4), np.zeros(4)),
    )
    game_rng = np.random.default_rng(seed ^ 0x6D5544)
    T = float(deadline)
    rows, error = [], None
    t0 = time.perf_counter()
    for i, tr in enumerate(trace):
        task = W._task_batch(cfg, tr, user_cpu)
        n_ev = len(fb.events)
        try:
            x = solver.solve_slot(state, task, game_rng, W.mean_snapshot(task, state, cfg))
        except Exception as e:
            error = {
                "slot": i,
                "type": type(e).__name__,
                "message": str(e)[:500],
                "traceback": traceback.format_exc()[-3000:],
            }
            break
        remote = x["assignment"] > 0
        e_vec = x["compute_e"] + x["prop_e"]
        ev = fb.events[n_ev:]
        rows.append(
            {
                "slot": i,
                "cost": float(np.sum(0.7 * x["delay"] + 0.3 * x["ud_energy"])),
                "delay": float(np.mean(x["delay"])),
                "ud_energy": float(np.sum(x["ud_energy"])),
                "suav_energy": float(np.mean(e_vec)),
                "suav_energy_each": e_vec.tolist(),
                "max_suav_energy": float(e_vec.max()),
                "remote_deadline_violations": int(np.sum(x["delay"][remote] > T + 1e-8)),
                "local_deadline_misses": int(np.sum(x["delay"][~remote] > T + 1e-8)),
                "max_remote_delay": float(x["delay"][remote].max()) if remote.any() else 0.0,
                "wall_s": x["wall"],
                "min_sep": x["min_sep"],
                "offloaded": int(remote.sum()),
                "q": state.suav_xy.tolist(),
                "q_next": x["next_state"].suav_xy.tolist(),
                "sca_stop": x["stage2"].message,
                "sca_iterations": x["stage2"].iterations,
                "stage1_sweeps": x["stage1"].sweeps,
                "stage1_converged": bool(x["stage1"].converged),
                "sca_continuous_sep_fallbacks": len(ev),
                "fallback_events": ev,
            }
        )
        state = x["next_state"]
    return {
        **W.CLASSIFICATION,
        "method": "OJTRTA",
        "seed": seed,
        "cond": cond,
        "deadline": T,
        "V": 100.0,
        "split": [70.0, 150.0],
        "channel": "mean",
        "rows": rows,
        "completed_slots": len(rows),
        "requested_slots": slots,
        "error": error,
        "episode_wall_s": time.perf_counter() - t0,
        "sca_continuous_sep_fallbacks": len(fb.events),
    }


def run_ocm_v1_audit(seed: int, cond: dict, overrides: dict | None = None, deadline: float = 1.0,
                     slots: int = 100, decoder_replay: bool = False) -> dict:
    """Run unmodified locked OCM-v1 with optional spec overrides and optional decoder replay."""
    check_eval_seed(seed)
    ov = dict(overrides or {})
    if deadline != 1.0:
        ov["deadline_s"] = float(deadline)
    res = W.run_ocm_episode(seed, cond, overrides=ov, slots=slots, decoder_replay=decoder_replay)
    # Fix deadline check if deadline != 1.0 (wave1.run_ocm_episode checks > 1+1e-8)
    if deadline != 1.0:
        T = float(deadline)
        engine = W.load_engine()
        spec = res["spec"]
        full = engine.run_episode(spec)
        for row_out, rec in zip(res["rows"], full["slot_records"]):
            owner = np.asarray(rec["assignment"])
            delay = np.asarray(rec["task_delay_s"])
            remote = owner > 0
            row_out["remote_deadline_violations"] = int(np.sum(delay[remote] > T + 1e-8))
            row_out["local_deadline_misses"] = int(np.sum(delay[~remote] > T + 1e-8))
        res["deadline"] = T
    else:
        res["deadline"] = 1.0
    return res


def job_path(job: dict) -> Path:
    return OUT3_PATH / job["stage_dir"] / "raw" / f"{job['tag']}.json.gz"


def execute_bc_job(job: dict):
    path = job_path(job)
    if path.exists():
        return job["tag"], "cached", 0.0
    t0 = time.perf_counter()
    try:
        kind = job["kind"]
        if kind == "ocm_lambda":
            res = run_ocm_v1_audit(
                job["seed"], job["cond"],
                overrides={"ocm_energy_score_weight": float(job["lam"])},
                deadline=1.0, slots=job.get("slots", 100), decoder_replay=False,
            )
            res["lam"] = float(job["lam"])
        elif kind == "ocm_tight_audit":
            res = run_ocm_v1_audit(
                job["seed"], job["cond"],
                overrides={}, deadline=float(job["deadline"]),
                slots=job.get("slots", 100), decoder_replay=True,
            )
        elif kind == "ojtrta_tight":
            res = run_ojtrta_deadline_episode(
                job["seed"], job["cond"], deadline=float(job["deadline"]), slots=job.get("slots", 100),
            )
        else:
            raise ValueError(f"Unknown job kind: {kind}")
        status = "complete" if not res.get("error") else "EPISODE_ERROR"
    except Exception as e:
        res = {
            **W.CLASSIFICATION,
            "error": {"type": type(e).__name__, "message": str(e)[:500], "traceback": traceback.format_exc()[-3000:]},
            "rows": [],
        }
        status = "JOB_EXCEPTION"
    res["job"] = job
    res["job_wall_s"] = time.perf_counter() - t0
    res["engine_sha256_at_end"] = W.sha256(W.ENGINE_PATH)
    W.atomic_json(path, res, gz=True)
    return job["tag"], status, res["job_wall_s"]


def run_pool(jobs: list[dict], workers: int, log_path: Path, label: str, executor_fn=execute_bc_job) -> dict:
    todo = [j for j in jobs if not job_path(j).exists()]
    stats = {"total": len(jobs), "cached": len(jobs) - len(todo), "complete": 0, "errors": [], "wall_s": 0.0}
    t0 = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} START {label} jobs={len(jobs)} todo={len(todo)} workers={workers}\n")
        f.flush()
        if todo:
            todo.sort(key=lambda j: -(j["cond"]["users"] ** 2 * (10 if "ojtrta" in j["kind"] else 1)))
            if workers == 1:
                for done, j in enumerate(todo, 1):
                    tag, status, wall = executor_fn(j)
                    if status == "complete":
                        stats["complete"] += 1
                    elif status != "cached":
                        stats["errors"].append((tag, status))
                    f.write(f"{time.strftime('%H:%M:%S')} [{done}/{len(todo)}] {tag} {status} {wall:.2f}s\n")
                    f.flush()
            else:
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
                    futs = {ex.submit(executor_fn, j): j for j in todo}
                    for done, fut in enumerate(as_completed(futs), 1):
                        try:
                            tag, status, wall = fut.result()
                        except Exception as e:
                            tag, status, wall = futs[fut]["tag"], f"WORKER_FAIL {e!r}", 0.0
                        if status == "complete":
                            stats["complete"] += 1
                        elif status != "cached":
                            stats["errors"].append((tag, status))
                        f.write(f"{time.strftime('%H:%M:%S')} [{done}/{len(todo)}] {tag} {status} {wall:.2f}s\n")
                        f.flush()
        stats["wall_s"] = time.perf_counter() - t0
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} END {label} {json.dumps(stats)}\n")
        f.flush()
    return stats
