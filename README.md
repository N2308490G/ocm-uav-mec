# Occupancy-Conditioned Matching (OCM) for Multi-UAV-Assisted MEC

Official code, clean-room comparators, pretrained DRL checkpoints, and audited summary evidence for the manuscript:

> **Online Offloading and Resource Allocation With Per-Slot Feasibility Guarantees in Multi-UAV-Assisted Multi-Access Edge Computing**  
> Wenbiao Yang, Ming Xie, and Zhiquan Liu  
> *Prepared for submission to IEEE/ACM Transactions on Networking (ToN).*

---

## 1. Artifact Scope, Provenance, and Scientific Governance

This repository is structured to comply with IEEE/ACM Artifact Review and Badging guidelines (**Artifacts Available** and **Artifacts Evaluated — Functional & Reusable**):

- **Immutable Algorithm Core:** `ocm/engine.py` (internal release tag `ocm_v1.0`, SHA-256 `1c070d546999fec079ed131e3fceb2c22b6103f02604d8a2b9b3f370649e863a`) is the exact, unmodified source file audited against all theorems, lemmas, propositions, and algorithms in the manuscript. Every evaluation runner verifies its SHA-256 digest before execution.
- **Non-Author-Equivalent Benchmark Classification:** All six comparators (`OJTRTA`, `EO`, `ERA`, `FLP`, `OCQ`, `PPO-JO`) plus the supplementary adaptive-penalty DRL diagnostic (`PPO-AP-KKT`, archived as `ppo_lag_kkt_seed*.pt` for filename compatibility) are **clean-room** implementations evaluated under a shared, declared development protocol (`formal_eligible = 0/60`, `formal_confirmed = 0/60`). No author source code from He *et al.* (IEEE ToN, Dec. 2025) is included or executed, and no formal cross-paper SOTA claim is made.
- **Preconditioned SCA Baseline Disclosure:** Clean-room `OJTRTA`, `EO`, `ERA`, and `OCQ` invoke `baselines/scaled_trajectory.py` (SHA-256 `6f5547ef...`), which solves each SCA subproblem in dimensionless coordinates via SciPy SLSQP; `baselines/wave2.py` provides the continuous-path safety wrapper used in the fallback study.
- **Holdout-Seed Isolation:** All reported evaluations use development seeds `76112501`–`76112510` (with disjoint RL training/validation seeds `76112001`–`76112410`). Reserved holdout seeds `86111001`–`86111032` remain strictly untouched and are rejected programmatically (`ValueError`) by all runners.

---

## 2. Repository Structure

```text
ocm-uav-mec/
├── ocm/
│   ├── __init__.py
│   └── engine.py                         # Locked OCM controller (SHA-256: 1c070d54...)
├── baselines/
│   ├── __init__.py
│   ├── clean_room_ojtrta/                # Clean-room He et al. equations, game, SCA, 36 unit tests
│   ├── scaled_trajectory.py              # Preconditioned SciPy SLSQP trajectory solver (SHA-256: 6f5547ef...)
│   ├── wave1.py                          # Shared 7-method runner, ablations, Nakagami-m adapter
│   ├── wave2.py                          # Safe-fallback SCA wrapper and tight-deadline runners
│   ├── wave3_common.py                   # Seed hygiene and immutability helpers
│   ├── ocm_v2.py                         # Exploratory relaxed-mask prototype (Supplement Sec. S-III)
│   ├── ppo_jo.py                         # Clean-room 4-head self-attention PPO-JO model & trainer
│   ├── ppo_lag_kkt.py                    # 3-seed adaptive-penalty PPO-AP-KKT diagnostic (Table S-V)
│   └── common_chronology.py              # Matched q(t) & q(t+1) chronology evaluator (Supplement Table S-IV)
├── checkpoints/
│   ├── ppo_jo_checkpoint.pt              # Pretrained PPO-JO policy (132,544 params, 529 KB)
│   ├── ppo_lag_kkt_seed20261211.pt       # Pretrained PPO-AP-KKT seed 20261211 (132,348 params, 1.05 MB)
│   ├── ppo_lag_kkt_seed20261212.pt       # Pretrained PPO-AP-KKT seed 20261212 (132,348 params, 1.05 MB)
│   └── ppo_lag_kkt_seed20261213.pt       # Pretrained PPO-AP-KKT seed 20261213 (132,348 params, 1.05 MB)
├── configs/
│   ├── reference_pilot_config.json       # Shared physical/channel/scenario parameters (Table II)
│   ├── acceptance_contract.json          # Preregistered evaluation gates and scenario cells
│   └── protocol_gate.json                # Machine-readable protocol-equivalence gate status
├── results/
│   ├── MASTER_EVIDENCE_SUMMARY.json      # Consolidated 10-seed benchmark, ablations, scalability, fading
│   ├── matching_control_summary.json     # Isolated JV vs. GreedyCost / GreedyRegret control (Table V)
│   ├── track4a_chronology_summary.json   # Common-chronology q(t)/q(t+1) audit (Table S-IV)
│   ├── track4b_ppolag_summary.json       # 3-seed PPO-AP-KKT evaluation summary (Table S-V)
│   ├── ocm_v1_stability_5000_audit.json  # 64-job / 320,000-slot long-horizon physical audit (Fig. 7a)
│   └── energy_decomposition_by_load.csv  # Flight vs. compute energy decomposition (Fig. 7b)
├── scripts/
│   ├── verify_artifact.py                # One-command SHA-256, unit-test, checkpoint & smoke verifier
│   ├── eval_benchmark.py                 # CLI runner for paired OCM vs. baseline/ablation episodes
│   ├── eval_matching_control.py          # CLI runner for isolated JV vs. GreedyCost / GreedyRegret controls
│   └── eval_checkpoints.py               # CLI evaluator for all shipped PyTorch .pt checkpoints
├── CHECKSUMS.sha256                      # Standard sha256sum manifest for core artifacts
├── CITATION.cff                          # Machine-readable citation metadata
├── LICENSE                               # MIT License
└── requirements.txt                      # Python package requirements
```

---

## 3. Cryptographic Manifest (Locked Code & Checkpoints)

Verify all core hashes directly using `shasum -a 256 -c CHECKSUMS.sha256` (macOS) or `sha256sum -c CHECKSUMS.sha256` (Linux):

| File | Description | Size / Params | SHA-256 (prefix) |
| :--- | :--- | :--- | :--- |
| `ocm/engine.py` | Locked OCM controller (`ocm_v1.0`) | 29.7 KB | `1c070d546999...` |
| `baselines/scaled_trajectory.py` | Preconditioned SLSQP SCA solver | 8.3 KB | `6f5547ef7665...` |
| `checkpoints/ppo_jo_checkpoint.pt` | Clean-room PPO-JO (`240` updates, `48k` transitions, seeds `76112001–400`) | 529 KB / 132,544 | `53a73bb71f7c...` |
| `checkpoints/ppo_lag_kkt_seed20261211.pt` | PPO-Lag-KKT seed `20261211` (`best@75` + `final@150`) | 1.05 MB / 132,348 | `ab9d575d06ba...` |
| `checkpoints/ppo_lag_kkt_seed20261212.pt` | PPO-Lag-KKT seed `20261212` (`best@50` + `final@150`) | 1.05 MB / 132,348 | `d806a1e5c639...` |
| `checkpoints/ppo_lag_kkt_seed20261213.pt` | PPO-Lag-KKT seed `20261213` (`best@25` + `final@150`) | 1.05 MB / 132,348 | `3aca0c067861...` |

> **Note on `ppo_lag_kkt_seed*.pt` (`PPO-AP-KKT`):** Each file stores both `state_dict` (best validation checkpoint reported in Table S-V) and `final_state_dict` (final update `150` after `90k` transitions per seed, `270k` across 3 seeds), plus the full training curve (`curve`). Because actor rewards penalize normalized violation magnitudes while multipliers update on binary slot-violation indicators, this check is documented in the manuscript as an adaptive-penalty PPO diagnostic (`PPO-AP-KKT`); original checkpoint filenames are retained for hash provenance. All checkpoints run deterministically on CPU with zero GPU requirement.

---

## 4. Environment & Installation

All experiments are **CPU-only** and pin single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) for deterministic timing and floating-point reproducibility.

```bash
git clone https://github.com/N2308490G/ocm-uav-mec.git
cd ocm-uav-mec
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested environment: Python `3.11.18`, NumPy `2.4.6`, SciPy `1.17.1`, PyTorch `2.15.0` (CPU), Matplotlib `3.11.2`.

---

## 5. Quickstart: One-Command Artifact Verification (~5 s)

Run the automated IEEE/ACM Artifact Evaluation verification script from the repository root:

```bash
python3 scripts/verify_artifact.py
```

This command checks:
1. SHA-256 digests of `ocm/engine.py`, `baselines/scaled_trajectory.py`, and all 4 `.pt` checkpoints;
2. Programmatic rejection of reserved holdout seeds (`86111001–86111032`);
3. All **36 unit tests** in `baselines/clean_room_ojtrta/tests/` (equations, KKT optimality, exact potential game, SCA tangents, provenance, and bit-exact numerical identity of `FrozenOCMAdapter` with `ocm/engine.py`);
4. A paired 10-slot smoke benchmark (`seed=76112501`, `M=40`, upper protocol) comparing locked **OCM** against **OJTRTA, EO, ERA, FLP, OCQ**, pretrained **PPO-JO**, and pretrained **PPO-Lag-KKT**, asserting zero OCM physical violations (`E_n <= 220 J`, `RemViol == 0`, `MinSep >= 10 m`, `H_LSA <= 169`);
5. Consistency of all audited summary files under `results/`.

Expected output excerpt:

```text
[1/5] Verifying SHA-256 digests of frozen code and checkpoints...
      OK  ocm/engine.py (1c070d546999...)
      ...
[3/5] Running clean_room_ojtrta unit test suite (36 tests)...
      Ran 36 tests in 0.09s  OK
[4/5] Running paired 10-slot smoke benchmark (seed=76112501, M=40, upper protocol)...
      Method             |  UD Cost | Delay (s) | UD E (J) | SUAV E (J) | Max E (J) | RemViol | MinSep (m)
      -------------------+----------+-----------+----------+------------+-----------+---------+-----------
      OCM (locked)       |    6.313 |    0.2202 |     4.97 |     153.61 |    163.84 |       0 |     632.21
      OJTRTA             |    6.479 |    0.2254 |     5.63 |     178.35 |    283.57 |       0 |     559.97
      ...
ALL ARTIFACT CHECKS PASSED in ~5s.
```

---

## 6. Reproducing Experiments & Evaluating Checkpoints

### 6.1 Paired Benchmark & Ablations (`scripts/eval_benchmark.py`)

Evaluate locked OCM, its ablations (`OCM-Fast`, `OCM-NoSearch`, `OCM-Hover`, `OCM-NoRepair`), and all clean-room baselines on identical exogenous traces:

```bash
# Default M=60 upper-bound protocol (100 slots, seed 76112501)
python3 scripts/eval_benchmark.py \
  --methods OCM OJTRTA EO ERA FLP OCQ PPO-JO \
  --users 60 --protocol upper --data-max 0.8 --suav-cpu 20.0 --seed 76112501 --slots 100

# Fixed-size heavy-load condition (M=100, D=0.8 Mb fixed)
python3 scripts/eval_benchmark.py \
  --methods OCM OCM-Fast OCM-Hover OCM-NoRepair OJTRTA \
  --users 100 --protocol fixed --data-max 0.8 --seed 76112501 --slots 100

# Stochastic Nakagami-m fading channel (Fig. 8b)
python3 scripts/eval_benchmark.py \
  --methods OCM OJTRTA --users 60 --protocol upper --channel nakagami --seed 76112501 --slots 100

# Tight remote deadline T^max = 0.6 s (Fig. 8c)
python3 scripts/eval_benchmark.py \
  --methods OCM PPO-JO PPO-JO+Decode --users 60 --protocol upper --deadline 0.6 --seed 76112501 --slots 100
```

### 6.2 Evaluating Pretrained DRL Checkpoints & Isolated Matching Controls

```bash
# Evaluate PPO-JO and all three PPO-AP-KKT best-validation checkpoints
python3 scripts/eval_checkpoints.py --users 60 --protocol upper --seed 76112501 --slots 100

# Attach OCM's certified resource allocator (+ExactDecode diagnostic)
python3 scripts/eval_checkpoints.py --users 60 --protocol fixed --exact-decode --seed 76112501 --slots 100

# Isolated matching attribution control: Modified JV vs. GreedyCost / GreedyRegret (Table V)
python3 scripts/eval_matching_control.py --users 60 --protocol upper --seed 76112501 --slots 100
```

### 6.3 Mapping Shipped `results/` Files to Paper Claims

| Paper Exhibit | Shipped Audited File | Key Verified Figures |
| :--- | :--- | :--- |
| Tables III–IV, Figs. 3–6 | `results/MASTER_EVIDENCE_SUMMARY.json` (`benchmark_7methods_10seeds`) | 10-seed, 25-condition 7-method benchmark; OCM mean rank `1.69/7`, `0/150` Pareto dominated, `25/25` cost & delay wins among deadline-compliant comparators, `92/100` wins vs. OJTRTA |
| Table V (matching rows) | `results/matching_control_summary.json` | Isolated JV vs. `GreedyCost` (`+30.36% / +20.95%` cost, `8.4x–35x` fewer infeasible quotas) and `GreedyRegret` (`+4.77% / +5.18%` cost on `25/25` conditions, `2.2x–2.4x` faster), `0` violations |
| Table V–VI, Fig. 7(c–d), Fig. 8(a–b) | `results/MASTER_EVIDENCE_SUMMARY.json` | Component ablations, $\lambda$-Pareto frontier, isolated scalability up to $M=150$ (`9.3x–12.0x` speedup for $M \ge 60$), 12-config OJTRTA sensitivity, Nakagami-$m$ fading |
| Fig. 7(a) | `results/ocm_v1_stability_5000_audit.json` | `64` jobs $\times$ `5,000` slots = `320,000` slots, `0` physical violations (`max E_n = 219.999 J`, `min sep = 44.32 m`) |
| Fig. 7(b) | `results/energy_decomposition_by_load.csv` | Mean flight energy `126.9–127.6 J` across $M \in [20, 100]$, compute utilization `4.1% -> 92.7%` of residual cap |
| Fig. 8(c), Table S-IV | `results/track4a_chronology_summary.json` | Common-chronology scoring (`q(t)` & `q(t+1)`): OCM `92/100` wins invariant; `0` vs. `103`/`169` remote violations at $T^{\max}\in\{0.6,0.7\}\,\mathrm{s}$ |
| Table S-V | `results/track4b_ppolag_summary.json` | 3-seed `PPO-AP-KKT` diagnostic (`best@75/50/25`): OCM wins `81/79/88` of `100` cells (`mean 82.7/100`) |

---

## 7. Citation

If you use this codebase or checkpoints, please cite our manuscript (see also `CITATION.cff`):

```bibtex
@article{yang2026ocm,
  title   = {Online Offloading and Resource Allocation With Per-Slot Feasibility Guarantees in Multi-UAV-Assisted Multi-Access Edge Computing},
  author  = {Yang, Wenbiao and Xie, Ming and Liu, Zhiquan},
  journal = {IEEE/ACM Transactions on Networking},
  year    = {2026},
  url     = {https://github.com/N2308490G/ocm-uav-mec},
  note    = {Under review; artifact release ocm\_v1.0 (SHA-256: 1c070d54)}
}
```

---

## 8. License

Released under the [MIT License](LICENSE). Third-party equations re-implemented cleanly from He *et al.* (IEEE ToN, vol. 33, no. 6, pp. 3179–3195, Dec. 2025) are independently authored clean-room code; no copyrighted third-party code or PDFs are distributed in this repository.
