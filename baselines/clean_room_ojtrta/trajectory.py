"""Successive-convex-approximation trajectory scaffold for OJTRTA Stage 2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .config import OJTRTAConfig
from .equations import minimum_synchronized_separation, propulsion_power_w
from .models import Stage1Decision, Stage2Decision, TaskBatch, VirtualQueues


class TrajectorySolveError(RuntimeError):
    pass


def induced_xi(speed_mps: np.ndarray, c3: float) -> np.ndarray:
    speed = np.asarray(speed_mps, dtype=np.float64)
    return np.sqrt(np.sqrt(c3 + speed**4 / 4.0) - speed**2 / 2.0)


def convex_quadratic_tangent(point: np.ndarray, reference: np.ndarray,
                             center: np.ndarray) -> np.ndarray:
    """Global affine lower bound of ||point-center||^2 at reference."""
    d_ref = np.asarray(reference) - np.asarray(center)
    return np.sum(d_ref**2, axis=-1) + 2.0 * np.sum(
        d_ref * (np.asarray(point) - np.asarray(reference)), axis=-1
    )


def induced_constraint_lower(q_next: np.ndarray, xi: np.ndarray,
                             q_reference: np.ndarray, xi_reference: np.ndarray,
                             q_current: np.ndarray, slot_duration_s: float) -> np.ndarray:
    displacement_lower = convex_quadratic_tangent(q_next, q_reference, q_current) / slot_duration_s**2
    xi_lower = xi_reference**2 + 2.0 * xi_reference * (xi - xi_reference)
    return xi_lower + displacement_lower


def rate_log_true(q_next: np.ndarray, user_xy: np.ndarray,
                  phi_m2: np.ndarray, height_m: float) -> np.ndarray:
    distance2 = np.sum((np.asarray(q_next) - np.asarray(user_xy)) ** 2, axis=-1)
    return np.log2(1.0 + np.asarray(phi_m2) / (height_m**2 + distance2))


def rate_log_lower(q_next: np.ndarray, user_xy: np.ndarray,
                   phi_m2: np.ndarray, height_m: float,
                   q_reference: np.ndarray) -> np.ndarray:
    q_next = np.asarray(q_next)
    user_xy = np.asarray(user_xy)
    q_reference = np.asarray(q_reference)
    phi = np.asarray(phi_m2)
    x = np.sum((q_next - user_xy) ** 2, axis=-1)
    x_ref = np.sum((q_reference - user_xy) ** 2, axis=-1)
    base = np.log2(1.0 + phi / (height_m**2 + x_ref))
    slope = -phi * np.log2(np.e) / (
        (phi + height_m**2 + x_ref) * (height_m**2 + x_ref)
    )
    return base + slope * (x - x_ref)


def separation_squared_lower(q_i: np.ndarray, q_j: np.ndarray,
                             reference_i: np.ndarray, reference_j: np.ndarray) -> float:
    d_ref = np.asarray(reference_i) - np.asarray(reference_j)
    d = np.asarray(q_i) - np.asarray(q_j)
    return float(np.dot(d_ref, d_ref) + 2.0 * np.dot(d_ref, d - d_ref))


@dataclass
class SCATrajectorySolver:
    config: OJTRTAConfig

    def solve(self, task: TaskBatch, current_suav_xy: np.ndarray,
              stage1: Stage1Decision, phi_suav_m2: np.ndarray,
              queues: VirtualQueues) -> Stage2Decision:
        current = np.asarray(current_suav_xy, dtype=np.float64)
        n_suav = len(current)
        assignment = stage1.resources.assignment
        bandwidth_share = stage1.resources.bandwidth_share
        pairs: list[tuple[int, int]] = []
        for n in range(n_suav):
            for user in np.flatnonzero(assignment == n + 2):
                pairs.append((n, int(user)))
        if not pairs and np.allclose(queues.propulsion_j, 0.0):
            return Stage2Decision(
                next_suav_xy=current.copy(), success=True, iterations=0,
                objective_trace=(0.0,), maximum_speed_mps=0.0,
                minimum_separation_m=minimum_synchronized_separation(current, current),
                message="no SUAV-served task and zero propulsion backlog; stationary optimum selected",
            )

        pair_suav = np.array([item[0] for item in pairs], dtype=np.int64)
        pair_user = np.array([item[1] for item in pairs], dtype=np.int64)
        k = len(pairs)
        q_reference = current.copy()
        xi_reference = induced_xi(np.zeros(n_suav), self.config.propulsion.c3)
        zeta_initial = (
            rate_log_true(
                q_reference[pair_suav], task.user_xy[pair_user],
                phi_suav_m2[pair_suav, pair_user], self.config.suav_height_m
            ) if k else np.array([], dtype=np.float64)
        )
        x = np.r_[q_reference.ravel(), xi_reference, zeta_initial]
        objective_trace: list[float] = []
        message = ""

        def unpack(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            q = vector[:2*n_suav].reshape(n_suav, 2)
            xi = vector[2*n_suav:3*n_suav]
            zeta = vector[3*n_suav:3*n_suav+k]
            return q, xi, zeta

        radio_numerator = (
            task.gamma_time[pair_user] * task.data_bits[pair_user]
            + task.gamma_energy[pair_user] * task.tx_power_w[pair_user] * task.data_bits[pair_user]
        ) if k else np.array([], dtype=np.float64)
        pair_bandwidth = bandwidth_share[pair_user] if k else np.array([], dtype=np.float64)
        if k and np.any(pair_bandwidth <= 0):
            raise TrajectorySolveError("Stage 2 received a non-positive bandwidth share")

        def objective(vector: np.ndarray) -> float:
            q, xi, zeta = unpack(vector)
            movement = np.linalg.norm(q - current, axis=1)
            speed = movement / self.config.propulsion.slot_duration_s
            radio = 0.0
            if k:
                radio = float(np.sum(
                    self.config.energy.lyapunov_v * radio_numerator
                    / (pair_bandwidth * self.config.suav_bandwidth_hz * zeta)
                ))
            power_surrogate = (
                self.config.propulsion.c1 * (
                    1.0 + 3.0 * speed**2 / self.config.propulsion.rotor_tip_speed_mps**2
                )
                + self.config.propulsion.c2 * xi
                + self.config.propulsion.c4 * speed**3
            )
            propulsion = float(np.dot(
                queues.propulsion_j,
                power_surrogate * self.config.propulsion.slot_duration_s
            ))
            return radio + propulsion

        bounds = (
            [(0.0, self.config.area_m)] * (2*n_suav)
            + [(1e-9, None)] * n_suav
            + [(1e-9, None)] * k
        )

        for outer in range(self.config.sca_max_iterations):
            q_ref = q_reference.copy()
            xi_ref = xi_reference.copy()

            def movement_constraint(vector: np.ndarray) -> np.ndarray:
                q, _, _ = unpack(vector)
                limit = self.config.max_speed_mps * self.config.propulsion.slot_duration_s
                return limit**2 - np.sum((q - current)**2, axis=1)

            def induced_constraint(vector: np.ndarray) -> np.ndarray:
                q, xi, _ = unpack(vector)
                lower = induced_constraint_lower(
                    q, xi, q_ref, xi_ref, current,
                    self.config.propulsion.slot_duration_s
                )
                return lower - self.config.propulsion.c3 / xi**2

            constraints: list[dict] = [
                {"type": "ineq", "fun": movement_constraint},
                {"type": "ineq", "fun": induced_constraint},
            ]
            if k:
                def rate_constraint(vector: np.ndarray) -> np.ndarray:
                    q, _, zeta = unpack(vector)
                    lower = rate_log_lower(
                        q[pair_suav], task.user_xy[pair_user],
                        phi_suav_m2[pair_suav, pair_user],
                        self.config.suav_height_m, q_ref[pair_suav]
                    )
                    return lower - zeta
                constraints.append({"type": "ineq", "fun": rate_constraint})
            if n_suav > 1:
                def separation_constraint(vector: np.ndarray) -> np.ndarray:
                    q, _, _ = unpack(vector)
                    return np.array([
                        separation_squared_lower(q[i], q[j], q_ref[i], q_ref[j])
                        - self.config.min_separation_m**2
                        for i in range(n_suav) for j in range(i + 1, n_suav)
                    ])
                constraints.append({"type": "ineq", "fun": separation_constraint})

            result = minimize(
                objective, x, method="SLSQP", bounds=bounds, constraints=constraints,
                options={"ftol": 1e-10, "maxiter": 400, "disp": False},
            )
            if not result.success:
                # SLSQP may stop with a directional-derivative warning after
                # several successful SCA steps.  A previously accepted point
                # is still feasible for the original movement/separation
                # constraints and was initialized at exact xi/zeta equality.
                # Retain it rather than replacing it with a failed iterate.
                # Failure of the first convex subproblem remains fatal.
                if objective_trace:
                    message = (
                        f"SCA numerical stop at iteration {outer}; retained last "
                        f"feasible iterate: {result.message}"
                    )
                    break
                raise TrajectorySolveError(f"SCA subproblem failed at iteration {outer}: {result.message}")
            x = result.x
            q_new, _, _ = unpack(x)
            movement = np.linalg.norm(q_new - current, axis=1)
            xi_new = induced_xi(movement / self.config.propulsion.slot_duration_s, self.config.propulsion.c3)
            # Start the next convex subproblem from exact equality values.
            zeta_new = (
                rate_log_true(
                    q_new[pair_suav], task.user_xy[pair_user],
                    phi_suav_m2[pair_suav, pair_user], self.config.suav_height_m
                ) if k else np.array([], dtype=np.float64)
            )
            x = np.r_[q_new.ravel(), xi_new, zeta_new]
            value = objective(x)
            objective_trace.append(value)
            q_reference, xi_reference = q_new, xi_new
            if len(objective_trace) > 1 and abs(objective_trace[-1] - objective_trace[-2]) < self.config.sca_tolerance:
                message = "SCA objective tolerance reached"
                break
        else:
            message = "SCA iteration cap reached"

        q_final, _, _ = unpack(x)
        speed = np.linalg.norm(q_final - current, axis=1) / self.config.propulsion.slot_duration_s
        minimum_separation = minimum_synchronized_separation(current, q_final)
        if np.max(speed) > self.config.max_speed_mps + 1e-6:
            raise TrajectorySolveError("final trajectory violates maximum speed")
        if minimum_separation < self.config.min_separation_m - 1e-6:
            raise TrajectorySolveError("final trajectory violates continuous separation")
        return Stage2Decision(
            next_suav_xy=q_final,
            success=True,
            iterations=len(objective_trace),
            objective_trace=tuple(objective_trace),
            maximum_speed_mps=float(np.max(speed)),
            minimum_separation_m=float(minimum_separation),
            message=message,
        )


def exact_stage2_objective(task: TaskBatch, decision: Stage2Decision,
                           current_suav_xy: np.ndarray, stage1: Stage1Decision,
                           phi_suav_m2: np.ndarray, queues: VirtualQueues,
                           config: OJTRTAConfig) -> float:
    """Evaluate the non-surrogate P2 objective for unit and regression tests."""
    assignment = stage1.resources.assignment
    total = 0.0
    for n in range(config.number_suav):
        ids = np.flatnonzero(assignment == n + 2)
        if len(ids):
            log_rate = rate_log_true(
                np.repeat(decision.next_suav_xy[n][None, :], len(ids), axis=0),
                task.user_xy[ids], phi_suav_m2[n, ids], config.suav_height_m
            )
            numerator = task.gamma_time[ids] * task.data_bits[ids] + task.gamma_energy[ids] * task.tx_power_w[ids] * task.data_bits[ids]
            total += float(np.sum(
                config.energy.lyapunov_v * numerator
                / (stage1.resources.bandwidth_share[ids] * config.suav_bandwidth_hz * log_rate)
            ))
    speed = np.linalg.norm(decision.next_suav_xy - current_suav_xy, axis=1) / config.propulsion.slot_duration_s
    total += float(np.dot(
        queues.propulsion_j,
        propulsion_power_w(speed, config.propulsion) * config.propulsion.slot_duration_s
    ))
    return total

