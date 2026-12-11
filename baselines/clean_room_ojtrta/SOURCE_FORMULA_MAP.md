# Clean-room OJTRTA source/formula map

The implementation is independent. “Source” below means the locally archived
publisher-layout article and matching author-v2 LaTeX source, not author code.

| Scientific component | Source equation/algorithm | Clean-room module | Test |
|---|---|---|---|
| Probabilistic LoS, large-scale loss, Nakagami power, rate | IEEE pp.3183–3184; author-v2 channel equations | `equations.py` | `test_channel_phi_identity` |
| Local delay and energy | author-v2 `eq.loc-delay-T`, `eq.loc-delay-E` | `equations.py` | `test_dbm_and_local_units` |
| Remote delay and UD transmission energy | author-v2 `eq.ec-delay`, `eq.trans-energy` | `equations.py` | chronology/KKT tests |
| SUAV compute energy | author-v2 `eq.uav-comp-energy`; IEEE p.3190 Table I | `equations.py`, `config.py` | `test_suav_energy_coefficient_and_queues` |
| Propulsion energy | author-v2 `eq.prop-energy` | `equations.py` | `test_propulsion_energy_is_power_times_slot` |
| Compute/propulsion virtual queues | author-v2 `eq.queue` | `equations.py`, `solver.py` | queue non-negativity and chronology tests |
| Fixed-profile KKT shares | author-v2 P1.1 and `eq.solution` | `resource_allocation.py` | KKT residual and random-simplex optimum test |
| Exact potential | author-v2 `eq.PF`, Theorems 3–4 | `game.py` | unilateral utility/potential-difference identity |
| Sequential best response | author-v2 Algorithm 1 | `game.py` | convergence and monotone-potential test |
| Trajectory P2/P2-prime and SCA | author-v2 Algorithm 2 and trajectory equations | `trajectory.py` | tangent lower bounds and feasible SCA smoke test |
| Four-step mixed chronology | author-v2 Algorithm 3 | `solver.py` | exact chronology test |
| Four publication metrics | Section VI metric definitions | `metrics.py` | metric identity test |
| Protocol A/B and 15 scenarios | frozen project protocol matrix | `protocols.py`, `formal_60cell.py` | protocol/grid/manifest tests |
| Checkpoint exact resume | project audit requirement | `episode.py` | interrupted/resumed scientific-output identity |
| Formal gate | revised machine gate | `config.py`, `formal_60cell.py` | formal-entry blocked test |
| Frozen OCM observation adapter | immutable OCM source, SHA `1c070d...` | `frozen_ocm_adapter.py` | exact identity under original rates |
| Paired common-input evaluation | project same-protocol requirement | `paired_evaluation.py`, `formal_60cell.py` | one-slot shared-trace smoke test |

## Source-closed chronology

The clean-room solver preserves the paper's mixed event order rather than
collapsing all radio service to a single coordinate convention:

1. current \(q(t)\): association/offloading and KKT resource allocation;
2. frozen Stage-1 decision: solve next \(q(t+1)\);
3. execute service and movement;
4. update computation and propulsion virtual queues.

## Unresolved supplement interfaces

Formal execution remains blocked until all of the following are supplied with
official-supplement page/section provenance and the supplement SHA-256:

- cycles/bit distribution/dependence/seeds/repetitions;
- carrier and Nakagami parameters/draw order/common RNG rule;
- propulsion `C1`–`C4`;
- separate compute/propulsion budgets and Lyapunov `V`;
- user initialization/headings/boundary/seeds/repetitions.

The synthetic test fixture supplies artificial values solely to exercise the
equations. It is rejected by formal provenance validation.

