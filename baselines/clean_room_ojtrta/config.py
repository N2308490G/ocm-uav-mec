"""Strongly validated configuration and publication gate controls."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

FINAL_SEED_FIRST = 86111001
FINAL_SEED_LAST = 86111032


class ProtocolGateError(RuntimeError):
    """Raised when formal paper-equivalent execution is not authorized."""


def _finite_positive(value: Any, name: str) -> float:
    value = float(value)
    if not (value > 0.0 and value < float("inf")):
        raise ValueError(f"{name} must be finite and positive")
    return value


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite JSON number")
    return float(value)


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _development_seed(value: Any, name: str) -> int:
    seed = _integer(value, name)
    if FINAL_SEED_FIRST <= seed <= FINAL_SEED_LAST:
        raise ValueError(f"{name}: reserved final seed prohibited")
    return seed


def _choice(value: Any, name: str, allowed: set[str]) -> str:
    result = _nonempty(value, name)
    if result not in allowed:
        raise ValueError(f"unsupported {name}: {result}")
    return result


def _nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _tuple_floats(values: Iterable[Any], name: str, length: int | None = None) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if length is not None and len(result) != length:
        raise ValueError(f"{name} must have length {length}")
    if any(not (v >= 0.0 and v < float("inf")) for v in result):
        raise ValueError(f"{name} must contain finite non-negative values")
    return result


@dataclass(frozen=True)
class Provenance:
    source_file: str
    page_or_section: str
    evidence_sha256: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Provenance":
        value = cls(
            source_file=_nonempty(data.get("source_file"), "provenance.source_file"),
            page_or_section=_nonempty(data.get("page_or_section"), "provenance.page_or_section"),
            evidence_sha256=_nonempty(data.get("evidence_sha256"), "provenance.evidence_sha256"),
        )
        if value.evidence_sha256 != "synthetic_fixture" and (len(value.evidence_sha256) != 64 or any(c not in "0123456789abcdef" for c in value.evidence_sha256)):
            raise ValueError("provenance.evidence_sha256 must be a SHA-256 digest")
        return value


@dataclass(frozen=True)
class CyclesPerBitConfig:
    distribution: str
    minimum: float
    maximum: float
    dependence: str
    seed: int
    repetitions: int
    provenance: Provenance

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CyclesPerBitConfig":
        minimum = _finite_positive(data.get("minimum"), "cycles.minimum")
        maximum = _finite_positive(data.get("maximum"), "cycles.maximum")
        if maximum < minimum:
            raise ValueError("cycles.maximum must be >= cycles.minimum")
        distribution = _nonempty(data.get("distribution"), "cycles.distribution")
        if distribution not in {"uniform", "fixed", "discrete_uniform"}:
            raise ValueError("unsupported cycles-per-bit distribution")
        seed = _development_seed(data.get("seed"), "cycles.seed")
        repetitions = _integer(data.get("repetitions"), "cycles.repetitions", 1)
        if distribution == "fixed" and minimum != maximum:
            raise ValueError("fixed cycles distribution needs equal bounds")
        if distribution == "discrete_uniform" and (not minimum.is_integer() or not maximum.is_integer()):
            raise ValueError("discrete cycles distribution needs integer bounds")
        return cls(
            distribution=distribution,
            minimum=minimum,
            maximum=maximum,
            dependence=_choice(data.get("dependence"), "cycles.dependence", {"independent", "independent_synthetic_fixture"}),
            seed=seed,
            repetitions=repetitions,
            provenance=Provenance.from_dict(data.get("provenance", {})),
        )


@dataclass(frozen=True)
class ChannelConfig:
    carrier_hz: float
    nakagami_m_los: float
    nakagami_m_nlos: float
    average_power_los: float
    average_power_nlos: float
    draw_order: str
    common_random_numbers: bool
    los_c1: float
    los_c2: float
    attenuation_los_db: float
    attenuation_nlos_db: float
    noise_dbm: float
    tx_power_w: float
    provenance: Provenance

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelConfig":
        draw_order = _nonempty(data.get("draw_order"), "channel.draw_order")
        if draw_order not in {"server_major_user_minor", "user_major_server_minor"}:
            raise ValueError("unsupported channel.draw_order")
        if type(data.get("common_random_numbers")) is not bool:
            raise ValueError("channel.common_random_numbers must be a JSON Boolean")
        return cls(
            carrier_hz=_finite_positive(data.get("carrier_hz"), "channel.carrier_hz"),
            nakagami_m_los=_finite_positive(data.get("nakagami_m_los"), "channel.nakagami_m_los"),
            nakagami_m_nlos=_finite_positive(data.get("nakagami_m_nlos"), "channel.nakagami_m_nlos"),
            average_power_los=_finite_positive(data.get("average_power_los"), "channel.average_power_los"),
            average_power_nlos=_finite_positive(data.get("average_power_nlos"), "channel.average_power_nlos"),
            draw_order=draw_order,
            common_random_numbers=data["common_random_numbers"],
            los_c1=_finite_positive(data.get("los_c1", 10.0), "channel.los_c1"),
            los_c2=_finite_positive(data.get("los_c2", 0.6), "channel.los_c2"),
            attenuation_los_db=_finite(data.get("attenuation_los_db", 1.0), "channel.attenuation_los_db"),
            attenuation_nlos_db=_finite(data.get("attenuation_nlos_db", 20.0), "channel.attenuation_nlos_db"),
            noise_dbm=_finite(data.get("noise_dbm", -98.0), "channel.noise_dbm"),
            tx_power_w=_finite_positive(data.get("tx_power_w", 0.1), "channel.tx_power_w"),
            provenance=Provenance.from_dict(data.get("provenance", {})),
        )


@dataclass(frozen=True)
class PropulsionConfig:
    c1: float
    c2: float
    c3: float
    c4: float
    rotor_tip_speed_mps: float
    slot_duration_s: float
    provenance: Provenance

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PropulsionConfig":
        return cls(
            c1=_finite_positive(data.get("c1"), "propulsion.c1"),
            c2=_finite_positive(data.get("c2"), "propulsion.c2"),
            c3=_finite_positive(data.get("c3"), "propulsion.c3"),
            c4=_finite_positive(data.get("c4"), "propulsion.c4"),
            rotor_tip_speed_mps=_finite_positive(
                data.get("rotor_tip_speed_mps", 120.0), "propulsion.rotor_tip_speed_mps"
            ),
            slot_duration_s=_finite_positive(data.get("slot_duration_s", 1.0), "propulsion.slot_duration_s"),
            provenance=Provenance.from_dict(data.get("provenance", {})),
        )


@dataclass(frozen=True)
class EnergyControlConfig:
    compute_budget_j: tuple[float, ...]
    propulsion_budget_j: tuple[float, ...]
    lyapunov_v: float
    provenance: Provenance

    @classmethod
    def from_dict(cls, data: dict[str, Any], number_suav: int) -> "EnergyControlConfig":
        compute = _tuple_floats(data.get("compute_budget_j", []), "energy.compute_budget_j", number_suav)
        propulsion = _tuple_floats(
            data.get("propulsion_budget_j", []), "energy.propulsion_budget_j", number_suav
        )
        return cls(
            compute_budget_j=compute,
            propulsion_budget_j=propulsion,
            lyapunov_v=_finite_positive(data.get("lyapunov_v"), "energy.lyapunov_v"),
            provenance=Provenance.from_dict(data.get("provenance", {})),
        )


@dataclass(frozen=True)
class InitializationConfig:
    user_spatial_distribution: str
    initial_heading_distribution: str
    boundary_rule: str
    seeds: tuple[int, ...]
    repetitions: int
    provenance: Provenance

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InitializationConfig":
        seeds = tuple(_development_seed(v, "initialization.seeds") for v in data.get("seeds", []))
        repetitions = _integer(data.get("repetitions"), "initialization.repetitions", 1)
        if not seeds or repetitions < 1:
            raise ValueError("initialization seeds and repetitions are required")
        if len(set(seeds)) != len(seeds) or len(seeds) != repetitions:
            raise ValueError("initialization needs one distinct seed per repetition")
        return cls(
            user_spatial_distribution=_choice(
                data.get("user_spatial_distribution"), "initialization.user_spatial_distribution", {"uniform_square", "fixed_center"}
            ),
            initial_heading_distribution=_choice(
                data.get("initial_heading_distribution"), "initialization.initial_heading_distribution", {"uniform_0_2pi", "zero"}
            ),
            boundary_rule=_choice(data.get("boundary_rule"), "initialization.boundary_rule", {"reflecting_square"}),
            seeds=seeds,
            repetitions=repetitions,
            provenance=Provenance.from_dict(data.get("provenance", {})),
        )


@dataclass(frozen=True)
class OJTRTAConfig:
    execution_mode: str
    number_suav: int
    area_m: float
    luav_xy: tuple[float, float]
    suav_initial_xy: tuple[tuple[float, float], ...]
    luav_height_m: float
    suav_height_m: float
    luav_cpu_hz: float
    suav_cpu_hz: float
    luav_bandwidth_hz: float
    suav_bandwidth_hz: float
    deadline_s: float
    max_speed_mps: float
    min_separation_m: float
    local_kappa: float
    suav_energy_per_cycle_j: float
    gamma_time: float
    gamma_energy: float
    game_max_sweeps: int
    game_tolerance: float
    sca_tolerance: float
    sca_max_iterations: int
    cycles: CyclesPerBitConfig
    channel: ChannelConfig
    propulsion: PropulsionConfig
    energy: EnergyControlConfig
    initialization: InitializationConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OJTRTAConfig":
        mode = _nonempty(data.get("execution_mode"), "execution_mode")
        if mode not in {"synthetic_unit_test", "scaffold_dry_run", "formal"}:
            raise ValueError("invalid execution_mode")
        number_suav = int(data.get("number_suav", 4))
        if number_suav < 1:
            raise ValueError("number_suav must be positive")
        luav_xy = _tuple_floats(data.get("luav_xy", [500.0, 500.0]), "luav_xy", 2)
        raw_suav = tuple(_tuple_floats(row, "suav_initial_xy row", 2) for row in data.get("suav_initial_xy", []))
        if len(raw_suav) != number_suav:
            raise ValueError("suav_initial_xy length must equal number_suav")
        gamma_time = _finite(data.get("gamma_time", 0.7), "gamma_time")
        gamma_energy = _finite(data.get("gamma_energy", 0.3), "gamma_energy")
        if abs(gamma_time + gamma_energy - 1.0) > 1e-12 or min(gamma_time, gamma_energy) < 0:
            raise ValueError("gamma weights must be non-negative and sum to one")
        varpi = _finite(data.get("suav_energy_per_cycle_j", 8.2e-9), "suav_energy_per_cycle_j")
        if varpi != 8.2e-9:
            raise ValueError("the closed publisher coefficient is exactly 8.2e-9 J/cycle")
        cfg = cls(
            execution_mode=mode,
            number_suav=number_suav,
            area_m=_finite_positive(data.get("area_m", 1000.0), "area_m"),
            luav_xy=(luav_xy[0], luav_xy[1]),
            suav_initial_xy=tuple((row[0], row[1]) for row in raw_suav),
            luav_height_m=_finite_positive(data.get("luav_height_m", 300.0), "luav_height_m"),
            suav_height_m=_finite_positive(data.get("suav_height_m", 100.0), "suav_height_m"),
            luav_cpu_hz=_finite_positive(data.get("luav_cpu_hz", 30e9), "luav_cpu_hz"),
            suav_cpu_hz=_finite_positive(data.get("suav_cpu_hz", 20e9), "suav_cpu_hz"),
            luav_bandwidth_hz=_finite_positive(data.get("luav_bandwidth_hz", 10e6), "luav_bandwidth_hz"),
            suav_bandwidth_hz=_finite_positive(data.get("suav_bandwidth_hz", 5e6), "suav_bandwidth_hz"),
            deadline_s=_finite_positive(data.get("deadline_s", 1.0), "deadline_s"),
            max_speed_mps=_finite_positive(data.get("max_speed_mps", 25.0), "max_speed_mps"),
            min_separation_m=_finite_positive(data.get("min_separation_m", 10.0), "min_separation_m"),
            local_kappa=_finite_positive(data.get("local_kappa", 1e-28), "local_kappa"),
            suav_energy_per_cycle_j=varpi,
            gamma_time=gamma_time,
            gamma_energy=gamma_energy,
            game_max_sweeps=int(data.get("game_max_sweeps", 200)),
            game_tolerance=_finite_positive(data.get("game_tolerance", 1e-12), "game_tolerance"),
            sca_tolerance=_finite_positive(data.get("sca_tolerance", 0.01), "sca_tolerance"),
            sca_max_iterations=int(data.get("sca_max_iterations", 30)),
            cycles=CyclesPerBitConfig.from_dict(data.get("cycles_per_bit", {})),
            channel=ChannelConfig.from_dict(data.get("channel", {})),
            propulsion=PropulsionConfig.from_dict(data.get("propulsion", {})),
            energy=EnergyControlConfig.from_dict(data.get("energy_control", {}), number_suav),
            initialization=InitializationConfig.from_dict(data.get("initialization", {})),
        )
        if cfg.game_max_sweeps < 1 or cfg.sca_max_iterations < 1:
            raise ValueError("iteration limits must be positive")
        return cfg

    def assert_publication_provenance(self) -> None:
        if self.execution_mode != "formal":
            raise ProtocolGateError("publication provenance applies only to formal mode")
        known_checks = {
            "number_suav": self.number_suav == 4,
            "area_m": abs(self.area_m - 1000.0) <= 1e-12,
            "luav_xy": np_allclose(self.luav_xy, (500.0, 500.0)),
            "suav_initial_xy": np_allclose(
                self.suav_initial_xy,
                ((100.0, 100.0), (100.0, 900.0), (900.0, 900.0), (900.0, 100.0)),
            ),
            "luav_height_m": abs(self.luav_height_m - 300.0) <= 1e-12,
            "suav_height_m": abs(self.suav_height_m - 100.0) <= 1e-12,
            "luav_cpu_hz": abs(self.luav_cpu_hz - 30e9) <= 1e-3,
            "suav_cpu_hz": abs(self.suav_cpu_hz - 20e9) <= 1e-3,
            "luav_bandwidth_hz": abs(self.luav_bandwidth_hz - 10e6) <= 1e-6,
            "suav_bandwidth_hz": abs(self.suav_bandwidth_hz - 5e6) <= 1e-6,
            "deadline_s": abs(self.deadline_s - 1.0) <= 1e-12,
            "max_speed_mps": abs(self.max_speed_mps - 25.0) <= 1e-12,
            "min_separation_m": abs(self.min_separation_m - 10.0) <= 1e-12,
            "local_kappa": abs(self.local_kappa - 1e-28) <= 1e-40,
            "gamma_time": abs(self.gamma_time - 0.7) <= 1e-12,
            "gamma_energy": abs(self.gamma_energy - 0.3) <= 1e-12,
            "channel_common_random_numbers": self.channel.common_random_numbers,
            "tx_power_w": abs(self.channel.tx_power_w - 0.1) <= 1e-12,
            "noise_dbm": abs(self.channel.noise_dbm + 98.0) <= 1e-12,
            "los_c1": abs(self.channel.los_c1 - 10.0) <= 1e-12,
            "los_c2": abs(self.channel.los_c2 - 0.6) <= 1e-12,
            "attenuation_los_db": abs(self.channel.attenuation_los_db - 1.0) <= 1e-12,
            "attenuation_nlos_db": abs(self.channel.attenuation_nlos_db - 20.0) <= 1e-12,
            "rotor_tip_speed_mps": abs(self.propulsion.rotor_tip_speed_mps - 120.0) <= 1e-12,
            "slot_duration_s": abs(self.propulsion.slot_duration_s - 1.0) <= 1e-12,
        }
        failed = [name for name, passed in known_checks.items() if not passed]
        if failed:
            raise ProtocolGateError(f"formal config contradicts source-closed parameters: {failed}")
        for name, provenance in (
            ("cycles", self.cycles.provenance),
            ("channel", self.channel.provenance),
            ("propulsion", self.propulsion.provenance),
            ("energy", self.energy.provenance),
            ("initialization", self.initialization.provenance),
        ):
            if provenance.evidence_sha256 == "synthetic_fixture":
                raise ProtocolGateError(f"{name} still uses synthetic provenance")
            if "supp" not in provenance.source_file.lower():
                raise ProtocolGateError(f"{name} does not cite the official supplement")


def np_allclose(first: Any, second: Any, tolerance: float = 1e-12) -> bool:
    """Small dependency-free nested numeric equality helper for gate checks."""
    try:
        left = tuple(tuple(float(x) for x in row) if isinstance(row, (tuple, list)) else float(row) for row in first)
        right = tuple(tuple(float(x) for x in row) if isinstance(row, (tuple, list)) else float(row) for row in second)
    except (TypeError, ValueError):
        return False
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if isinstance(a, tuple) or isinstance(b, tuple):
            if not isinstance(a, tuple) or not isinstance(b, tuple) or len(a) != len(b):
                return False
            if any(abs(x - y) > tolerance for x, y in zip(a, b)):
                return False
        elif abs(a - b) > tolerance:
            return False
    return True


def load_config(path: str | Path) -> OJTRTAConfig:
    return OJTRTAConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_protocol_gate(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    validator = root / "diagnostics/ocm_core_20261124/validate_ojtrta_protocol_gate.py"
    status_path = root / "diagnostics/ocm_core_20261124/ojtrta_protocol_gate_status.json"
    if not validator.is_file() or not status_path.is_file():
        # Standalone release package: fail closed so formal paper-equivalent
        # execution cannot be accidentally authorized without a closed gate.
        return {
            "gate_closed": False,
            "paper_equivalent_execution_allowed": False,
            "validator_returncode": 2,
            "validator_stdout": "",
            "validator_stderr": "protocol gate remains open in standalone release",
        }
    command = [sys.executable, str(validator)]
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True, check=False)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["validator_returncode"] = completed.returncode
    status["validator_stdout"] = completed.stdout
    status["validator_stderr"] = completed.stderr
    return status


def assert_formal_execution_allowed(config: OJTRTAConfig, project_root: str | Path) -> dict[str, Any]:
    config.assert_publication_provenance()
    status = run_protocol_gate(project_root)
    if status.get("validator_returncode") != 0 or not status.get("gate_closed"):
        raise ProtocolGateError(
            "formal OJTRTA execution is blocked until validate_ojtrta_protocol_gate.py returns zero"
        )
    if not status.get("paper_equivalent_execution_allowed"):
        raise ProtocolGateError("protocol gate did not authorize paper-equivalent execution")
    return status

