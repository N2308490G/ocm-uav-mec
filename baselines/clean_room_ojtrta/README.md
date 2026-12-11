# Clean-room OJTRTA scaffold

This directory is an independent equation-level implementation scaffold based
on the locally archived 17-page publisher-layout article for He et al., *IEEE
Transactions on Networking*, vol. 33, no. 6, pp. 3179–3195, and the matching
author-v2 LaTeX source. It does not contain, import, or execute author code or a
third-party optimizer.

## Current authorization state

- Source scaffold: allowed.
- Synthetic equation/unit tests: allowed.
- Formal curve alignment: blocked.
- 60-cell paper-equivalent evaluation: blocked.
- Final seeds `86111001`–`86111032`: blocked.

`formal_60cell.py` invokes the project machine gate before creating random
state. With the present `gate_closed=false`, it raises `ProtocolGateError`.

## Implemented source chronology

1. `game.py` and `resource_allocation.py`: with current positions `q(t)` fixed,
   sequential best response determines offloading, and the square-root KKT
   formulas allocate normalized CPU and bandwidth shares.
2. `trajectory.py`: with Stage-1 decisions fixed, a SciPy SLSQP implementation
   solves each SCA convex approximation for `q(t+1)`. This is independent code,
   not a CVX or author-code reproduction.
3. `solver.py`: tasks are served and SUAVs move. The SUAV computation coefficient
   is hard-validated as `8.2e-9 J/cycle`.
4. `equations.py`: only after service and movement are the compute and
   propulsion virtual queues updated. There is no application-task backlog.

## Five strong configuration interfaces

The formal configuration cannot parse until all five supplement-dependent
groups are supplied with values and SHA-256-bound provenance:

1. cycles/bit distribution, dependence, seeds, and repetitions;
2. carrier and Nakagami parameters, average powers, draw order, and common RNG;
3. propulsion `C1`–`C4`;
4. separate compute/propulsion budgets and Lyapunov `V`;
5. UD spatial/headings/boundary initialization, seeds, and repetitions.

Use `configs/ojtrta_formal_confirmed.template.json`. The synthetic fixture is
for unit tests only and is rejected by formal provenance validation.

## Frozen symmetric protocols

- Protocol A: `D_m(t) ~ Uniform(0.2, D_axis) Mb`, `T=100`.
- Protocol B: `D_m(t) = D_axis Mb`, `T=80`.

The 15 scenarios are five user counts, five task-size-axis values, and five
SUAV CPU capacities. Four metrics are emitted per scenario. Missing and tied
cells never count as wins.

## Validation now

```bash
cd <repo_root>/baselines
export CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -s clean_room_ojtrta/tests -v
```

## Frozen OCM-v1 paired adapter

`frozen_ocm_adapter.py` verifies the immutable OCM-v1 SHA-256 before and after
construction. It does not edit or monkeypatch the source. It injects a shared
full-band rate observation into a context whose remaining construction is
line-for-line equivalent to the frozen `prepare_context`, then invokes the
original quota search, Hungarian matching, resource decoder, and motion code.

The adapter has a mandatory numerical identity test: with the frozen OCM
development channel matrix as input, every assignment, delay, energy, share,
next position, score, and NFE must be exactly equal to the original
`solve_slot`. Formal paired episodes use the same tasks, user mobility, and
LoS/NLoS fading draws for OCM-v1 and clean-room OJTRTA; each controller's rates
are recomputed at its own causal UAV positions.

## One-command closure after the official supplement arrives

1. Save it as `papers/supp1-3581531.pdf`.
2. Copy the template to `configs/ojtrta_formal_confirmed.json` and fill every
   null field from the supplement. Set each provenance SHA-256 to the exact
   supplement digest and cite its page/section.
3. Run:

```bash
bash clean_room_ojtrta/scripts/close_gate_and_prepare_alignment.sh \
  <repo_root> \
  <repo_root>/papers/supp1-3581531.pdf \
  <repo_root>/baselines/clean_room_ojtrta/configs/ojtrta_formal_confirmed.json
```

The command transactionally validates provenance, reruns all unit tests,
backs up the gate, closes the five fields, requires validator return code zero,
and prepares the non-holdout alignment manifest. It does **not** execute a
controller episode. To close the gate and immediately run the non-holdout
paired 60-cell set for each protocol, append `--execute`:

```bash
bash clean_room_ojtrta/scripts/close_gate_and_prepare_alignment.sh \
  <repo_root> \
  <repo_root>/papers/supp1-3581531.pdf \
  <repo_root>/baselines/clean_room_ojtrta/configs/ojtrta_formal_confirmed.json \
  --execute
```

This still uses only the completed non-reserved alignment seeds. The final
holdout additionally requires a separate hash-bound release file.

## Scientific limitations

Passing these tests establishes equation consistency, dimensional consistency,
KKT stationarity of P1.1, finite best-response convergence on tested fixtures,
SCA lower-bound correctness, queue non-negativity, chronology, metric identities,
and checkpoint reproducibility. It does not establish that hidden publication
parameters are correct, that the entire nonlinear program is globally optimal,
or that OCM-v1 is SOTA.

