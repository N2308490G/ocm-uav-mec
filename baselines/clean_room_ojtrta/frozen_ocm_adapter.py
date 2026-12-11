"""Hash-locked observation adapter for the frozen OCM-v1 controller.

The adapter does not edit or monkeypatch the frozen source. It constructs the
same context as ``prepare_context`` while accepting a shared exogenous rate
matrix, then calls the frozen occupancy search and resource decoder. A unit
test requires numerical identity with frozen ``solve_slot`` when the injected
rates equal the original development channel function.
"""

from __future__ import annotations

import hashlib
import importlib.util
import time
from pathlib import Path
from types import ModuleType

import numpy as np

from .models import TaskBatch

EXPECTED_OCM_SHA256 = "1c070d546999fec079ed131e3fceb2c22b6103f02604d8a2b9b3f370649e863a"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_ocm(project_root: str | Path) -> tuple[ModuleType, Path]:
    root = Path(project_root).resolve()
    candidates = [
        root / "ocm" / "engine.py",
        root.parent / "ocm" / "engine.py",
        root / "runs/ocm_v1_fullgrid_dev_20261110_b/source/engine.py",
    ]
    path = next((p for p in candidates if p.is_file()), candidates[0])
    actual = _sha256(path)
    if actual != EXPECTED_OCM_SHA256:
        raise RuntimeError(f"frozen OCM-v1 source hash mismatch: {actual}")
    spec = importlib.util.spec_from_file_location("ocm_frozen_engine", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.SOURCE_SHA256 != EXPECTED_OCM_SHA256:
        raise RuntimeError("imported OCM-v1 module reports a different source hash")
    return module, path


class FrozenOCMAdapter:
    def __init__(self, project_root: str | Path, *, users: int, slots: int,
                 seed: int, data_min_mbit: float, data_max_mbit: float,
                 suav_cpu_ghz: float, carrier_hz: float, split: str = "frozen_test"):
        self.module, self.source_path = load_frozen_ocm(project_root)
        self.spec = self.module.canonical_spec({
            "architecture": "ocm_v1",
            "users": int(users),
            "slots": int(slots),
            "seed": int(seed),
            "case_id": "clean_room_shared_observation_adapter",
            "split": split,
            "data_min_mbit": float(data_min_mbit),
            "data_max_mbit": float(data_max_mbit),
            "suav_cpu_ghz": float(suav_cpu_ghz),
            "carrier_hz": float(carrier_hz),
            "population": 8,
            "generations": 6,
            "ocm_motion_speed_mps": 10.0,
            "ocm_energy_score_weight": 0.35,
            "ocm_energy_repair_rounds": 3,
            "energy_budget_j": 220.0,
            "deadline_s": 1.0,
            "max_speed_mps": 25.0,
            "minimum_separation_m": 10.0,
        })

    @property
    def source_sha256(self) -> str:
        return _sha256(self.source_path)

    def solve_slot(self, task: TaskBatch, observed_velocity: np.ndarray,
                   server_xy: np.ndarray, full_band_rates_bps: np.ndarray,
                   rng: np.random.Generator) -> dict:
        if self.source_sha256 != EXPECTED_OCM_SHA256:
            raise RuntimeError("OCM-v1 source changed after adapter construction")
        start = time.perf_counter()
        c = self.module
        rates = np.asarray(full_band_rates_bps, dtype=np.float64)
        server_xy = np.asarray(server_xy, dtype=np.float64)
        velocity = np.asarray(observed_velocity, dtype=np.float64)
        if rates.shape != (5, task.users) or server_xy.shape != (5, 2) or velocity.shape != (task.users, 2):
            raise ValueError("shared OCM observation shape mismatch")
        if np.any(rates <= 0) or not np.all(np.isfinite(rates)):
            raise ValueError("shared full-band rates must be finite and positive")

        next_xy, flight, distance, mode, attempts = c.certified_causal_motion(
            task.user_xy, velocity, server_xy, task.cycles, self.spec
        )
        cpu = np.array([30.0, *([self.spec["suav_cpu_ghz"]] * 4)]) * 1e9
        a = task.cycles[None, :] / cpu[:, None]
        b = task.data_bits[None, :] / rates
        ld = task.cycles / task.user_cpu_hz
        le = 1e-28 * task.user_cpu_hz**2 * task.cycles
        lc = 0.7 * ld + 0.3 * le
        context = dict(
            a=a, b=b, sa=np.sqrt(a), sb=np.sqrt(b),
            atoms=np.stack((a, b, np.sqrt(a * b)), axis=-1) / self.spec["deadline_s"],
            data=task.data_bits, cycles=task.cycles, ld=ld, le=le, lc=lc,
            C0=max(float(lc.sum()), 1e-12), E0=max(float(le.sum()), 1e-12),
            cap=np.r_[np.inf, np.maximum(0.0, self.spec["energy_budget_j"] - flight)],
            flight=flight, q=server_xy, qnext=next_xy, users=task.users,
            weight=self.spec["ocm_energy_score_weight"], deadline=self.spec["deadline_s"],
            repair_rounds=self.spec["ocm_energy_repair_rounds"], rates=rates,
            path_distance=distance, motion_mode=mode, motion_attempts=attempts,
        )
        plan, counters, trace = c.search_quotas(context, rng, self.spec)
        remote = plan["owner"] > 0
        local = ~remote
        if not np.array_equal(np.bincount(plan["owner"], minlength=6), plan["quota"]):
            raise ArithmeticError("adapter final occupancy not realized exactly")
        if np.any(plan["suav_energy"] > self.spec["energy_budget_j"] + 1e-8):
            raise ArithmeticError("adapter final action exceeds frozen OCM energy cap")
        if np.any(plan["delay"][remote] > self.spec["deadline_s"] + 1e-8):
            raise ArithmeticError("adapter final action exceeds remote deadline")
        if distance < self.spec["minimum_separation_m"] - 1e-9:
            raise ArithmeticError("adapter final action violates path separation")
        diagnostics = dict(counters)
        diagnostics.update(
            ud_local_energy_j=float(plan["ud_energy"][local].sum()),
            ud_radio_energy_j=float(plan["ud_energy"][remote].sum()),
            maximum_spectral_load=float(plan["spectral_load"].max()),
            minimum_offload_deadline_slack_s=(
                float(np.min(self.spec["deadline_s"] - plan["delay"][remote]))
                if remote.any() else self.spec["deadline_s"]
            ),
            minimum_suav_energy_slack_j=float(
                self.spec["energy_budget_j"] - plan["suav_energy"].max()
            ),
            observation_adapter=True,
            source_sha256=EXPECTED_OCM_SHA256,
        )
        return {
            "assignment": plan["owner"].copy(),
            "delay": plan["delay"].copy(),
            "ud_energy": plan["ud_energy"].copy(),
            "cpu_share": plan["cpu_share"].copy(),
            "bandwidth_share": plan["bandwidth_share"].copy(),
            "next_xy": next_xy.copy(),
            "suav_energy": plan["suav_energy"].copy(),
            "path_separation_m": float(distance),
            "cost": float(plan["cost"]),
            "nfe": int(counters["true_resource_decodes"]),
            "master_trace": trace,
            "controller_diagnostics": diagnostics,
            "controller_wall_s": time.perf_counter() - start,
            "source_sha256": EXPECTED_OCM_SHA256,
        }

