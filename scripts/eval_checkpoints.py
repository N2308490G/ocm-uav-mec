#!/usr/bin/env python3
"""Evaluate shipped RL baseline checkpoints (PPO-JO and 3-seed PPO-Lag-KKT).

Loads pretrained PyTorch checkpoints from checkpoints/ (CPU-only, deterministic)
and evaluates them on identical exogenous traces alongside locked OCM.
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
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines"
if str(BASELINES) not in sys.path:
    sys.path.insert(0, str(BASELINES))

import ppo_jo as P3  # noqa: E402
import ppo_lag_kkt as P4  # noqa: E402
import wave1 as W  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and evaluate shipped RL checkpoints.")
    parser.add_argument(
        "--family",
        choices=["all", "ppo_jo", "ppo_lag_kkt"],
        default="all",
        help="Checkpoint family to evaluate.",
    )
    parser.add_argument("--users", type=int, default=60)
    parser.add_argument("--protocol", choices=["upper", "fixed"], default="upper")
    parser.add_argument("--data-max", type=float, default=0.8)
    parser.add_argument("--suav-cpu", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=76112501)
    parser.add_argument("--slots", type=int, default=100)
    parser.add_argument("--exact-decode", action="store_true", help="Attach OCM's certified resource allocator.")
    parser.add_argument(
        "--use-final",
        action="store_true",
        help="For PPO-Lag-KKT, load final_state_dict (upd=150) instead of best validation state_dict.",
    )
    args = parser.parse_args()

    cond = {
        "users": args.users,
        "data_min_mbit": 0.2 if args.protocol == "upper" else args.data_max,
        "data_max_mbit": args.data_max,
        "suav_cpu_ghz": args.suav_cpu,
    }
    print(f"Evaluating checkpoints on {cond} | seed={args.seed} | slots={args.slots} | exact_decode={args.exact_decode}")
    print("Checkpoint / Model          | Params  |  UD Cost | Delay (s) | SUAV E (J) | Max E (J) | RemViol | Slots>220J")
    print("----------------------------+---------+----------+-----------+------------+-----------+---------+-----------")

    # Locked OCM reference on the same trace
    ocm_res = W.run_ocm_episode(args.seed, cond, slots=args.slots)
    ocm_m = W.episode_metrics(ocm_res["rows"])
    ocm_gt220 = sum(1 for r in ocm_res["rows"] if max(r["suav_energy_each"]) > 220.0 + 1e-8)
    print(
        f"{'OCM (locked reference)':<27s} | {'N/A':>7s} | {ocm_m['ud_total_cost']:8.3f} | {ocm_m['mean_task_delay_s']:9.4f} | "
        f"{ocm_m['suav_mean_energy_j']:10.2f} | {ocm_m['max_per_slot_suav_energy_j']:9.2f} | {ocm_m['remote_deadline_violations']:7d} | "
        f"{ocm_gt220:10d}"
    )

    if args.family in ("all", "ppo_jo"):
        ck_path = ROOT / "checkpoints/ppo_jo_checkpoint.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = P3.PPOJOActorCritic(
            ud_dim=int(ck.get("ud_dim", P3.UD_FEAT_DIM)),
            uav_dim=int(ck.get("uav_dim", P3.UAV_FEAT_DIM)),
            hidden=int(ck.get("hidden", 96)),
        )
        model.load_state_dict(ck["state_dict"])
        res = P3.evaluate_ppo_episode(
            model, args.seed, cond, slots=args.slots, deterministic=True, use_exact_decoder=args.exact_decode
        )
        m = W.episode_metrics(res["rows"])
        gt220 = sum(1 for r in res["rows"] if max(r["suav_energy_each"]) > 220.0 + 1e-8)
        print(
            f"{'ppo_jo_checkpoint.pt':<27s} | {int(ck['n_params']):7d} | {m['ud_total_cost']:8.3f} | {m['mean_task_delay_s']:9.4f} | "
            f"{m['suav_mean_energy_j']:10.2f} | {m['max_per_slot_suav_energy_j']:9.2f} | {m['remote_deadline_violations']:7d} | "
            f"{gt220:10d}"
        )

    if args.family in ("all", "ppo_lag_kkt"):
        key = "final_state_dict" if args.use_final else "state_dict"
        for s_id in (20261211, 20261212, 20261213):
            ck_path = ROOT / f"checkpoints/ppo_lag_kkt_seed{s_id}.pt"
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = P4.PPOLagKKTActorCritic()
            model.load_state_dict(ck[key])
            res = P4.eval_lag_episode(
                model, args.seed, cond, slots=args.slots, use_exact_decoder=args.exact_decode
            )
            m = W.episode_metrics(res["rows"])
            gt220 = sum(1 for r in res["rows"] if max(r["suav_energy_each"]) > 220.0 + 1e-8)
            tag = f"ppo_lag_s{s_id} ({'upd150' if args.use_final else 'best@' + str(ck['best_upd'])})"
            print(
                f"{tag:<27s} | {int(ck['n_params']):7d} | {m['ud_total_cost']:8.3f} | {m['mean_task_delay_s']:9.4f} | "
                f"{m['suav_mean_energy_j']:10.2f} | {m['max_per_slot_suav_energy_j']:9.2f} | {m['remote_deadline_violations']:7d} | "
                f"{gt220:10d}"
            )


if __name__ == "__main__":
    main()
