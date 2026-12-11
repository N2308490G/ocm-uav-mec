from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from clean_room_ojtrta.config import OJTRTAConfig, load_config
from clean_room_ojtrta.models import TaskBatch

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_CONFIG = ROOT / "clean_room_ojtrta/configs/synthetic_unit_test.json"


def config() -> OJTRTAConfig:
    return load_config(SYNTHETIC_CONFIG)


def config_dict() -> dict:
    return json.loads(SYNTHETIC_CONFIG.read_text(encoding="utf-8"))


def one_suav_config() -> OJTRTAConfig:
    data = config_dict()
    data["number_suav"] = 1
    data["suav_initial_xy"] = [[100.0, 100.0]]
    data["energy_control"]["compute_budget_j"] = [100.0]
    data["energy_control"]["propulsion_budget_j"] = [220.0]
    return OJTRTAConfig.from_dict(data)


def tiny_task(users: int = 4, *, data_bits: float = 1000.0,
              cycles_per_bit: float = 1000.0,
              user_cpu_hz: float = 1e9) -> TaskBatch:
    xy = np.column_stack((np.linspace(420.0, 580.0, users), np.linspace(450.0, 550.0, users)))
    return TaskBatch(
        data_bits=np.full(users, data_bits),
        cycles_per_bit=np.full(users, cycles_per_bit),
        deadline_s=np.ones(users),
        user_cpu_hz=np.full(users, user_cpu_hz),
        user_xy=xy,
        gamma_time=np.full(users, 0.7),
        gamma_energy=np.full(users, 0.3),
        tx_power_w=np.full(users, 0.1),
    )


def formalized_config_dict() -> dict:
    data = config_dict()
    data["execution_mode"] = "formal"
    data["local_kappa"] = 1e-28
    digest = "a" * 64
    for key in ("cycles_per_bit", "channel", "propulsion", "energy_control", "initialization"):
        data[key]["provenance"] = {
            "source_file": "papers/supp1-3581531.pdf",
            "page_or_section": f"synthetic completed fixture for {key}",
            "evidence_sha256": digest,
        }
    return data

