"""Successive-convex-approximation trajectory scaffold for OJTRTA Stage 2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from clean_room_ojtrta.config import OJTRTAConfig
from clean_room_ojtrta.equations import minimum_synchronized_separation, propulsion_power_w
from clean_room_ojtrta.models import Stage1Decision, Stage2Decision, TaskBatch, VirtualQueues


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
class ScaledSCATrajectorySolver:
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

            # Same convex subproblem, reparameterized for numerical conditioning.
            # All scale factors are positive and fixed before this subproblem.
            limit = self.config.max_speed_mps * self.config.propulsion.slot_duration_s
            dt = self.config.propulsion.slot_duration_s
            origin = np.r_[current.ravel(), np.zeros(n_suav+k)]
            scale = np.r_[np.full(2*n_suav, limit),
                          np.full(n_suav, self.config.propulsion.c3**.25),
                          np.maximum(x[3*n_suav:],1e-9)]
            objective_scale = max(abs(objective(x)), 1.0)
            def raw(z): return origin + scale*z
            def objective_jac(vector):
                q, xi, zeta = unpack(vector)
                d = q-current
                norm = np.linalg.norm(d,axis=1)
                p = self.config.propulsion
                grad_q = queues.propulsion_j[:,None] * (
                    6*p.c1*d/(p.rotor_tip_speed_mps**2*dt)
                    + 3*p.c4*norm[:,None]*d/dt**2)
                grad_xi = queues.propulsion_j*p.c2*dt
                grad_zeta = -self.config.energy.lyapunov_v*radio_numerator/(pair_bandwidth*self.config.suav_bandwidth_hz*zeta**2) if k else np.zeros(0)
                return np.r_[grad_q.ravel(),grad_xi,grad_zeta]
            dim=len(x)
            def move_jac(vector):
                q,_,_=unpack(vector)
                a=np.zeros((n_suav,dim))
                for n in range(n_suav):a[n,2*n:2*n+2]=-2*(q[n]-current[n])
                return a
            def induced_jac(vector):
                q,xi,_=unpack(vector)
                a=np.zeros((n_suav,dim))
                for n in range(n_suav):
                    a[n,2*n:2*n+2]=2*(q_ref[n]-current[n])/dt**2
                    a[n,2*n_suav+n]=2*xi_ref[n]+2*self.config.propulsion.c3/xi[n]**3
                return a
            funcs=[(movement_constraint,move_jac,np.full(n_suav,limit**2)),
                   (induced_constraint,induced_jac,np.full(n_suav,np.sqrt(self.config.propulsion.c3)))]
            if k:
                dref=q_ref[pair_suav]-task.user_xy[pair_user]
                zref=self.config.suav_height_m**2+np.sum(dref*dref,axis=1)
                phi=phi_suav_m2[pair_suav,pair_user]
                slope=-phi*np.log2(np.e)/((phi+zref)*zref)
                def rate_jac(vector):
                    q,_,_=unpack(vector);a=np.zeros((k,dim))
                    for j,n in enumerate(pair_suav):
                        a[j,2*n:2*n+2]=2*slope[j]*(q[n]-task.user_xy[pair_user[j]])
                        a[j,3*n_suav+j]=-1.
                    return a
                funcs.append((rate_constraint,rate_jac,scale[3*n_suav:]))
            if n_suav>1:
                sep_pairs=[(i,j) for i in range(n_suav) for j in range(i+1,n_suav)]
                def sep_jac(vector):
                    a=np.zeros((len(sep_pairs),dim))
                    for z,(i,j) in enumerate(sep_pairs):
                        d=q_ref[i]-q_ref[j];a[z,2*i:2*i+2]=2*d;a[z,2*j:2*j+2]=-2*d
                    return a
                sep_scale=np.array([max(np.sum((q_ref[i]-q_ref[j])**2),self.config.min_separation_m**2) for i,j in sep_pairs])
                funcs.append((separation_constraint,sep_jac,sep_scale))
            norm_cons=[{"type":"ineq","fun":lambda z,f=f,s=s:f(raw(z))/s,
                        "jac":lambda z,j=j,s=s:j(raw(z))*scale[None,:]/s[:,None]}
                       for f,j,s in funcs]
            norm_bounds=[(None if lo is None else (lo-o)/s,None if hi is None else (hi-o)/s)
                         for (lo,hi),o,s in zip(bounds,origin,scale)]
            # Validate analytical gradients against deterministic central differences
            # at the first SCA reference point of each actual solve.
            z0=(x-origin)/scale
            if outer==0:
                from scipy.optimize import check_grad
                gerr=check_grad(lambda z:objective(raw(z))/objective_scale,
                               lambda z:objective_jac(raw(z))*scale/objective_scale,z0)
                if not np.isfinite(gerr) or gerr>1e-4:
                    raise TrajectorySolveError(f"scaled objective derivative check failed {gerr}")
                for c in norm_cons:
                    delta=1e-5
                    numeric=np.column_stack([(c["fun"](z0+delta*np.eye(dim)[i])-c["fun"](z0-delta*np.eye(dim)[i]))/(2*delta) for i in range(dim)])
                    analytic=c["jac"](z0)
                    if not np.allclose(numeric,analytic,rtol=1e-5,atol=1e-6):
                        raise TrajectorySolveError("scaled constraint derivative check failed")
            result = minimize(
                lambda z:objective(raw(z))/objective_scale, z0,
                jac=lambda z:objective_jac(raw(z))*scale/objective_scale,
                method="SLSQP", bounds=norm_bounds, constraints=norm_cons,
                options={"ftol": 1e-10, "maxiter": 400, "disp": False},
            )
            if result.success:
                max_violation=max(max(0.,float(-np.min(c["fun"](result.x)))) for c in norm_cons)
                if max_violation>1e-7:
                    result.success=False;result.message=f"scaled solution infeasible ({max_violation})"
            result.x=raw(result.x)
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

