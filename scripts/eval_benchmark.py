#!/usr/bin/env python3
"""Reproducible CLI runner for paired single-condition or multi-method evaluations.

Supports locked OCM, clean-room analytical baselines (OJTRTA, EO, ERA, FLP, OCQ),
pretrained PPO-JO, OCM component ablations, Nakagami-m fading, and tight deadlines.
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
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines"
if str(BASELINES) not in sys.path:
    sys.path.insert(0, str(BASELINES))

import ppo_jo as P3  # noqa: E402
import wave1 as W  # noqa: E402

OCM_ABLATIONS = {
    "OCM": {},
    "OCM-Fast": {"population": 4, "generations": 3},
    "OCM-NoSearch": {"population": 1, "generations": 1},
    "OCM-Hover": {"ocm_motion_speed_mps": 0.0},
    "OCM-NoRepair": {"ocm_energy_repair_rounds": 0},
}


def run_method(method: str, seed: int, cond: dict, slots: int, channel: str, deadline: float) -> dict:
    if method in OCM_ABLATIONS:
        overrides = dict(OCM_ABLATIONS[method])
        if deadline != 1.0:
            overrides["deadline_s"] = deadline
        if channel == "nakagami":
            assert method == "OCM" and deadline == 1.0, "Nakagami adapter supports locked OCM at T^max=1.0 s"
            return W.run_ocm_adapter_episode(seed, cond, channel="nakagami", slots=slots)
        return W.run_ocm_episode(seed, cond, overrides=overrides, slots=slots)
    if method in ("OJTRTA", "EO", "ERA", "FLP", "OCQ"):
        assert deadline == 1.0, "Use baselines/common_chronology.py for tight-deadline OJTRTA evaluations"
        return W.run_reference_episode(method, seed, cond, channel=channel, slots=slots)
    if method in ("PPO-JO", "PPO-JO+Decode"):
        ck = torch.load(ROOT / "checkpoints/ppo_jo_checkpoint.pt", map_location="cpu", weights_only=False)
        model = P3.PPOJOActorCritic(
            ud_dim=int(ck.get("ud_dim", P3.UD_FEAT_DIM)),
            uav_dim=int(ck.get("uav_dim", P3.UAV_FEAT_DIM)),
            hidden=int(ck.get("hidden", 96)),
        )
        model.load_state_dict(ck["state_dict"])
        return P3.evaluate_ppo_episode(
            model,
            seed,
            cond,
            slots=slots,
            deadline_s=deadline,
            deterministic=True,
            use_exact_decoder=(method == "PPO-JO+Decode"),
        )
    raise ValueError(f"Unsupported method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired OCM vs. baseline episode(s).")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["OCM", "OJTRTA"],
        choices=list(OCM_ABLATIONS) + ["OJTRTA", "EO", "ERA", "FLP", "OCQ", "PPO-JO", "PPO-JO+Decode"],
        help="Controllers to evaluate on identical exogenous traces.",
    )
    parser.add_argument("--users", type=int, default=60, help="Number of user devices M.")
    parser.add_argument("--protocol", choices=["upper", "fixed"], default="upper", help="Task-size protocol.")
    parser.add_argument("--data-max", type=float, default=0.8, help="Task size upper bound / fixed size (Mb).")
    parser.add_argument("--suav-cpu", type=float, default=20.0, help="Per-SUAV CPU capacity (GHz).")
    parser.add_argument("--seed", type=int, default=76112501, help="Development seed in 76112501-76112510.")
    parser.add_argument("--slots", type=int, default=100, help="Episode horizon T.")
    parser.add_argument("--channel", choices=["mean", "nakagami"], default="mean", help="Channel model.")
    parser.add_argument("--deadline", type=float, default=1.0, help="Task deadline T^max (s).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    cond = {
        "users": args.users,
        "data_min_mbit": 0.2 if args.protocol == "upper" else args.data_max,
        "data_max_mbit": args.data_max,
        "suav_cpu_ghz": args.suav_cpu,
    }
    print(f"Condition: {cond} | seed={args.seed} | slots={args.slots} | channel={args.channel} | T^max={args.deadline}s")
    print("Method        |  UD Cost | Delay (s) | UD E (J) | SUAV E (J) | Max E (J) | RemViol | MinSep (m) | Mean ms")
    print("--------------+----------+-----------+----------+------------+-----------+---------+------------+--------")
    summary = {}
    for m in args.methods:
        res = run_method(m, args.seed, cond, args.slots, args.channel, args.deadline)
        met = W.episode_metrics(res["rows"])
        summary[m] = met
        print(
            f"{m:<13s} | {met['ud_total_cost']:8.3f} | {met['mean_task_delay_s']:9.4f} | {met['ud_cumulative_energy_j']:8.2f} | "
            f"{met['suav_mean_energy_j']:10.2f} | {met['max_per_slot_suav_energy_j']:9.2f} | {met['remote_deadline_violations']:7d} | "
            f"{met['min_continuous_separation_m']:10.2f} | {1e3 * met['wall_mean_s']:7.2f}"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"cond": cond, "seed": args.seed, "results": summary}, indent=2), encoding="utf-8")
        print(f"Saved summary to {args.out}")


if __name__ == "__main__":
    main()
