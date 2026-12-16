# Occupancy-Conditioned Matching (OCM) for Multi-UAV-Assisted MEC

Official code, clean-room comparators, pretrained DRL checkpoints, and audited summary evidence for the manuscript:

> **Online Offloading and Resource Allocation With Per-Slot Feasibility Guarantees in Multi-UAV-Assisted Multi-Access Edge Computing**  
> Wenbiao Yang, Ming Xie, and Zhiquan Liu  
> *Prepared for submission to IEEE/ACM Transactions on Networking (ToN).*

---

## 1. Artifact Scope, Provenance, and Scientific Governance

This repository packages the locked OCM controller, clean-room comparators, pretrained checkpoints, per-episode Wave 5 matching-control index, and archived summary tables supporting the manuscript:

- **Immutable Algorithm Core:** `ocm/engine.py` (internal release tag `ocm_v1.0`, SHA-256 `1c070d546999fec079ed131e3fceb2c22b6103f02604d8a2b9b3f370649e863a`) is the exact, unmodified source file audited against all theorems, lemmas, propositions, and algorithms in the manuscript. Every evaluation runner verifies its SHA-256 digest before execution.
- **Non-Author-Equivalent Benchmark Classification:** All six comparators (`OJTRTA`, `EO`, `ERA`, `FLP`, `OCQ`, `PPO-JO`) plus the supplementary adaptive-penalty DRL diagnostic (`PPO-AP-KKT`, archived as `ppo_lag_kkt_seed*.pt` for filename compatibility) are **clean-room** implementations evaluated under a shared, declared development protocol (`formal_eligible = 0/60`, `formal_confirmed = 0/60`, `paper_equivalent_execution_allowed = false`). Although the official IEEE Xplore supplement (`supp1-3581531.pdf`, SHA-256 `6d6b768c...`) has been obtained and audited (`configs/protocol_gate.json`), it contains only Proofs I–XIV and Supplementary Table I with no simulation parameters, leaving all 21 reproducibility-audit specification items unreported. No author source code from He *et al.* (IEEE ToN, Dec. 2025) is included or executed, and no formal cross-paper SOTA claim is made.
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
│   ├── matching_control_summary.json     # Solver-swap JV vs. GreedyCost / GreedyRegret summary (Table V)
│   ├── wave5_episode_index.json          # Complete 375-episode Wave 5 source index (125 JV + 250 greedy)
│   ├── track4a_chronology_summary.json   # Common-chronology q(t)/q(t+1) audit (Table S-IV)
│   ├── track4b_ppolag_summary.json       # 3-seed PPO-AP-KKT evaluation summary (Table S-V)
│   ├── ocm_v1_stability_5000_audit.json  # 64-job / 320,000-slot long-horizon physical audit (Fig. 7a)
│   ├── optimality_and_S_audit_summary.json # Prop. 3 25,000-slot dual LB, slot-36 diagnostic & primary-S audit (Tables III, V, S-VI)
│   └── energy_decomposition_by_load.csv  # Flight vs. compute energy decomposition (Fig. 7b)
├── scripts/
│   ├── verify_artifact.py                # Quick SHA-256, unit-test, 10-slot smoke & evidence consistency verifier
│   ├── eval_benchmark.py                 # CLI runner for paired OCM vs. baseline/ablation episodes
│   ├── eval_matching_control.py          # Single-episode CLI runner for JV vs. GreedyCost / GreedyRegret controls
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
| `checkpoints/ppo_lag_kkt_seed20261211.pt` | PPO-AP-KKT seed `20261211` (`best@75` + `final@150`) | 1.05 MB / 132,348 | `ab9d575d06ba...` |
| `checkpoints/ppo_lag_kkt_seed20261212.pt` | PPO-AP-KKT seed `20261212` (`best@50` + `final@150`) | 1.05 MB / 132,348 | `d806a1e5c639...` |
| `checkpoints/ppo_lag_kkt_seed20261213.pt` | PPO-AP-KKT seed `20261213` (`best@25` + `final@150`) | 1.05 MB / 132,348 | `3aca0c067861...` |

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

## 5. Quickstart: Quick Consistency Verification (~5 s)

Run the quick consistency verification script from the repository root. This script strictly separates four lightweight tiers—**source-file SHA-256 hash checks**, **short smoke execution**, **episode-index re-aggregation** (of the 375 indexed Wave 5 episode records, *not* raw per-slot trace replay), and **summary-only checks** (archived JSON provenance/key fields only; does *not* rerun the 1,750-episode benchmark, recompute all derived statistics from raw traces, or constitute independent Artifact Evaluation badging):

```bash
python3 scripts/verify_artifact.py
```

This command checks:
1. **Source-file SHA-256 hashes:** digests of `ocm/engine.py`, `baselines/scaled_trajectory.py`, all 4 `.pt` checkpoints, and every entry in `CHECKSUMS.sha256`;
2. **Holdout-seed guard:** programmatic rejection of reserved holdout seeds (`86111001–86111032`);
3. **Unit tests (36 tests) & CLI/boundary regressions:** `baselines/clean_room_ojtrta/tests/` (equations, KKT optimality, exact potential game, SCA tangents, provenance, and bit-exact numerical identity of `FrozenOCMAdapter` with `ocm/engine.py`), plus CLI regressions for `OCM-NoSearch`/`OCM-NoRepair`/`OCM-Static`/`OCM-CostOnly` and the tier-2 common-translation separation fallback (`12 m -> 2 m`);
4. **Short 10-slot smoke benchmark** (`seed=76112501`, `M=40`, upper protocol): locked **OCM** vs. **OJTRTA, EO, ERA, FLP, OCQ**, pretrained **PPO-JO**, and pretrained **PPO-AP-KKT**, asserting zero OCM physical violations (`E_n <= 220 J`, `RemViol == 0`, `MinSep >= 10 m`, `H_LSA <= 169`);
5. **Evidence checks under `results/` and `configs/`**, distinguishing:
   - **Episode-index re-aggregation:** re-aggregates all `375` indexed Wave 5 episode records in `results/wave5_episode_index.json` (verifying `greedy_producer_script_sha256 = a661438c...` on all 250 greedy records and `aggregation_script_sha256 = 2e585f1d...`) against `results/matching_control_summary.json` (does not replay 375 raw per-slot trajectory files);
   - **Summary-only checks:** checks archived provenance and key fields in `configs/protocol_gate.json`, `MASTER_EVIDENCE_SUMMARY.json`, `optimality_and_S_audit_summary.json`, `track4a_chronology_summary.json`, `track4b_ppolag_summary.json`, and `ocm_v1_stability_5000_audit.json`.

Illustrative output format (not a substitute for an actual verification log):

```text
[1/5] [SOURCE-FILE SHA-256 HASHES] Verifying frozen code, checkpoints, and CHECKSUMS.sha256...
      OK  ocm/engine.py (1c070d546999...)
      OK  CHECKSUMS.sha256 (17/17 manifest entries matched)
[3/5] Running clean_room_ojtrta unit test suite (36 tests) & CLI/boundary regressions...
      Ran 36 tests ... OK
      OK  CLI ablation regression (OCM-NoSearch/NoRepair/Static/CostOnly) & tier-2 common-translation guard ...
[4/5] [SHORT 10-SLOT SMOKE] Running paired 10-slot smoke benchmark (seed=76112501, M=40, upper protocol)...
      ...
[5/5] Validating evidence under results/ & configs/ (episode-index re-aggregation vs. summary-only checks)...
      OK  [EPISODE-INDEX RE-AGGREGATION] wave5_episode_index.json (375 indexed records; ...)
      OK  [SUMMARY-ONLY CHECK] configs/protocol_gate.json, MASTER_EVIDENCE_SUMMARY.json, optimality_and_S_audit_summary.json, ...
ALL QUICK CONSISTENCY CHECKS PASSED in ~6s.
```

---

## 6. Reproducing Experiments & Evaluating Checkpoints

### 6.1 Paired Benchmark & Ablations (`scripts/eval_benchmark.py`)

Evaluate locked OCM, its Table V ablations (`OCM-NoSearch` / `OCM-Fast`, `OCM-Static` / `OCM-Hover`, `OCM-NoRepair` with `R=1`, `OCM-CostOnly` with `lambda=0`), and all clean-room baselines on identical exogenous traces (`EO` and `OCQ` default to the manuscript's Wave 2 continuous-path safe-iterate fallback wrapper; pass `--no-safe-fallback` to disable it, and incomplete/failed episodes exit with code `1` rather than summarizing partial slots):

```bash
# Default M=60 upper-bound protocol (100 slots, seed 76112501)
python3 scripts/eval_benchmark.py \
  --methods OCM OJTRTA EO ERA FLP OCQ PPO-JO \
  --users 60 --protocol upper --data-max 1.0 --suav-cpu 20.0 --seed 76112501 --slots 100

# Fixed-size heavy-load condition (M=100, D=1.0 Mb fixed)
python3 scripts/eval_benchmark.py \
  --methods OCM OCM-NoSearch OCM-Static OCM-NoRepair OCM-CostOnly OJTRTA \
  --users 100 --protocol fixed --data-max 1.0 --seed 76112501 --slots 100

# Stochastic Nakagami-m fading channel (Fig. 8b)
python3 scripts/eval_benchmark.py \
  --methods OCM OJTRTA --users 60 --protocol upper --data-max 1.0 --channel nakagami --seed 76112501 --slots 100

# Tight remote deadline T^max = 0.6 s (Fig. 8c native hybrid chronology; see baselines/common_chronology.py for matched q(t)/q(t+1) scoring)
python3 scripts/eval_benchmark.py \
  --methods OCM OJTRTA PPO-JO PPO-JO+Decode --users 60 --protocol upper --data-max 1.0 --deadline 0.6 --seed 76112501 --slots 100
```

### 6.2 Evaluating Pretrained DRL Checkpoints & Isolated Matching Controls

```bash
# Evaluate PPO-JO and all three PPO-AP-KKT best-validation checkpoints
python3 scripts/eval_checkpoints.py --users 60 --protocol upper --seed 76112501 --slots 100

# Attach OCM's certified resource allocator (+ExactDecode diagnostic)
python3 scripts/eval_checkpoints.py --users 60 --protocol fixed --exact-decode --seed 76112501 --slots 100

# Single-episode solver-swap matching control demo: Modified JV vs. GreedyCost / GreedyRegret
# (Table V summarizes the full archived 5-seed x 25-condition records in results/wave5_episode_index.json)
python3 scripts/eval_matching_control.py --users 60 --protocol upper --seed 76112501 --slots 100
```

### 6.3 Mapping Shipped `results/` Files to Paper Claims

| Paper Exhibit | Shipped Audited File | Key Verified Figures |
| :--- | :--- | :--- |
| Tables III–IV, Figs. 3–6 | `results/MASTER_EVIDENCE_SUMMARY.json` (`benchmark_7methods_10seeds`) | 10-seed, 25-condition 7-method benchmark; OCM mean rank `1.69/7`, `0/150` Pareto dominated, `88/100` rank-1 cells among comparators with `<0.01%` remote violations (`91/100` among strictly `0%` remote-violation comparators; `25/25` cost & delay wins under both filters), `92/100` wins vs. OJTRTA (`0` violations among the 7 main-benchmark controllers) |
| Prop. 3, Tables III, V, S-VI | `results/optimality_and_S_audit_summary.json` | Full `25,000`-slot universal dual lower bound (`mean 0.523%`, `median 0.349%`, `p95 1.588%`, `p99 2.658%`, `max 15.410%`, `21,949/25,000 <= 1%`), slot-36 reassignment diagnostic (`-8.36%` $S$, true gap $\in [9.12\%, 15.41\%]$), post-hoc primary objective $S$ across `1,750` episodes (`25/25` condition-mean `#1`, `250/250` vs. OJTRTA), `0/927,275` offloaded timeouts, and `5`-seed ablation $\Delta S$ |
| Table V (matching rows) | `results/matching_control_summary.json` + `results/wave5_episode_index.json` | 5-seed solver-swap control (`375` indexed episodes: `125` matched Wave 1 JV + `250` archived greedy produced by `a661438c...` and aggregated by `2e585f1d...`; visited quota sequences may diverge; uncontrolled wall-clock timings omitted). `GreedyCost`: `+30.36% / +20.95%` cost increase (`23.15% / 17.15%` JV savings), unified assignment-failure rate `14.68% / 22.87%` vs. JV `0.43% / 3.96%` (`34.3x / 5.8x`). `GreedyRegret` (Vogel-style): `+4.77% / +5.18%` cost increase (`4.53% / 4.91%` JV savings), unified assignment-failure rate `0.46% / 7.76%` vs. JV `0.43% / 3.96%` (`1.1x / 2.0x`). Both lose `25/25` conditions on cost and delay to JV and preserve `0` safety violations |
| Table V–VI, Fig. 7(c–d), Fig. 8(a–b) | `results/MASTER_EVIDENCE_SUMMARY.json` | Component ablations, $\lambda$-Pareto frontier, isolated scalability up to $M=150$ (`9.3x–12.0x` speedup for $M \ge 60$), 12-config OJTRTA sensitivity, Nakagami-$m$ fading |
| Fig. 7(a) | `results/ocm_v1_stability_5000_audit.json` | `64` jobs $\times$ `5,000` slots = `320,000` slots, `0` physical violations (`max E_n = 219.999 J`, `min sep = 44.32 m`) |
| Fig. 7(b) | `results/energy_decomposition_by_load.csv` | 16-seed $\times$ 80-slot load decomposition: mean flight energy `126.9–127.6 J` across $M \in [20, 100]$, local UD energy share `4.1% -> 92.7%` of total UD energy, mean SUAV compute `18.6% -> 58.2%` of residual cap |
| Fig. 8(c), Table S-IV | `results/track4a_chronology_summary.json` | Common-chronology scoring (`q(t)` & `q(t+1)`): OCM `92/100` wins invariant; `0` vs. `103`/`169` remote violations at $T^{\max}\in\{0.6,0.7\}\,\mathrm{s}$ |
| Table S-V | `results/track4b_ppolag_summary.json` | 3-seed `PPO-AP-KKT` diagnostic (`best@75/50/25`): OCM wins `81/79/88` of `100` cells (`mean 82.7/100`); `115/125/77` per-SUAV worst-mean $>220\,\mathrm{J}$ episodes (`80/82/37` fleet-mean) |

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
