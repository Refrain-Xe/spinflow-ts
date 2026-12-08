# $\mathbb{Z}_2$-SpinFlow (`spinflow-ts`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**Equivariant spin-flow resolves silent spin-symmetry locking in reactive chemistry**

**Yang Li**<sup>1,†</sup>, **Chengyi Yang**<sup>1,†</sup>, **Fangyuan Zhou**<sup>2</sup>, **Wenkun Luo**<sup>1</sup> & **Jun Zhou**<sup>1,*</sup>

<sup>1</sup> *Hunan Provincial Key Laboratory of Cytochemistry & Hunan Provincial Key Laboratory of Materials Protection for Electric Power and Transportation, School of Chemistry and Pharmaceutical Engineering, Changsha University of Science and Technology, Changsha 410114, China*  
<sup>2</sup> *College of Chemistry and Chemical Engineering, Central South University, Changsha 410083, China*  
<sup>†</sup> These authors contributed equally. <sup>*</sup> Corresponding author: `zhoujun@csust.edu.cn`

---

## Overview

Foundation datasets for reactive machine-learning interatomic potentials (MLIPs) and automated reaction-network discovery rely heavily on restricted Kohn–Sham density functional theory (RKS). Across stretched transition states beyond the Coulson–Fischer bifurcation, however, closed-shell RKS solvers silently converge to variationally unstable saddle points without raising a convergence warning—introducing a systematic one-sided positive energy bias into reaction barriers and downstream MLIPs.

Predicting an open-shell singlet ($M_S = 0$) broken-symmetry spin density directly from 3D nuclear coordinates faces an exact $O(3)\times\mathbb{Z}_2$ symmetry obstruction: swapping $\alpha$ and $\beta$ spins produces two degenerate solutions ($+\mathbf{m}^\star$ and $-\mathbf{m}^\star$) with zero conditional mean, and spatial point-group symmetries exchanging radical centers confine any continuous deterministic $O(3)$-equivariant regressor to the $g$-symmetric subspace orthogonal to $\pm\mathbf{m}^\star$ (forcing collapse onto $\mathbf{0}$ even under sign-invariant losses).

This repository provides the complete source code, unit tests, audited benchmark logs, Source Data workbooks, and figure-reproduction scripts for **$\mathbb{Z}_2$-SpinFlow**, a hybrid **neural–manifold** electronic-structure framework:

1. **$O(3)\times\mathbb{Z}_2$-Equivariant Conditional Spin-Flow (`remote_ref/equivariant_jfit_net.py`)**:
   - Six-layer $O(3)$-equivariant tensor-field architecture (`9.98M` parameters, `11` active all-electron training elements `H, B, C, N, O, F, Si, P, S, Cl, Br` within a `22`-element auxiliary-basis schema) with total-density, instability-gate ($p_{\mathrm{BS}}$), and exact odd-symmetric rectified-flow ODE heads ($\mathbf{v}_{\mathrm{odd}}(\mathbf{c}_t,t) = \tfrac{1}{2}[\mathbf{v}_\theta(\mathbf{c}_t,t)-\mathbf{v}_\theta(-\mathbf{c}_t,t)]$, parity error $<10^{-6}$).
   - **Bochner-SPD Coulomb Metric ($M_{\mathrm{AT\text{-}SPD}} \succ 0$, Proposition 1)**: $O(N_{\mathrm{aux}} + N^2)$ unconditionally positive-definite surrogate combining exact on-site `def2-universal-jfit` blocks with a stationary attenuated `erf` long-range kernel, eliminating the negative eigenvalues induced by hard distance truncation ($R < 4.0\text{ Å}$).
2. **Calibrated Pre-DFT Out-of-Distribution Abstention**:
   - Enforces zero-DFT input-verifiable abstention for unseen elements ($Z_a \notin \mathcal{V}_{\mathrm{train}}$), non-neutral species ($Q \neq 0$), and large assemblies ($N_{\mathrm{atoms}} > 40$ for scalar density initialization $\mathbf{D}_0$), routing directly to the zero-parameter orbital-manifold layer.
3. **Zero-Parameter Orbital-Manifold Transport & Multireference Handoff (`remote_ref/sella_bridge.py`, `remote_scripts/bench_apuks_uno_casscf.py`)**:
   - Local Kabsch + Löwdin ($S^{-1/2}$) aligned subspace extrapolation (**`G-Ext-DIIS`**) with GPU external stability guarding (**`CF-Guard`**) for transition-state trajectories across elements, basis sets, and functionals.
   - Automated broken-symmetry Unrestricted Natural Orbital (**`BS-UNO`**) initialization for `DF-CASSCF` and `FIC-NEVPT2`/`SC-NEVPT2`.

---

## Verified Key Findings (Synced with Manuscript & Source Data)

| Benchmark / Audit | Key Result |
|---|---|
| **Transition1x** (`ωB97X-D/def2-SVP`, $n=10{,}073$) | `17.0%` (1,717) RKS-unstable; `11.1%` (1,114) $>1\text{ kcal mol}^{-1}$; `5.0%` (506) $>5\text{ kcal mol}^{-1}$ (max `108.20`) |
| **RGD1-Clean-500** (`ωB97X-D/def2-SVP`, zero overlap) | `33.8%` (169/500) RKS-unstable; `16.4%` (82/500) $>5\text{ kcal mol}^{-1}$ (`10.7%`, 16/150 at native `B3LYP/def2-TZVP`) |
| **RGD1 Full Archive Screen** ($n=176{,}992$) | `195.5 s` on 1 V100S GPU (`1.10 ms mol⁻¹`); flags `29.25%` of `155,124` zero-overlap entries |
| **OMol25 Blind Audit** ($n=2{,}532$ $M_S=0$ frames) | `11` zero-overlap entries `1.68–42.89 kcal mol⁻¹` below published ORCA `.gbw` references (`ωB97M-V/def2-TZVPD+VV10`) |
| **Downstream PaiNN MLIP** (3-seed, 5-fold CV) | Unscreened RKS severe-BS MAE `10.96 ± 0.12` (bias `+8.10 ± 0.28`) $\to$ zero-DFT curation **`6.32 ± 0.15 kcal mol⁻¹`** (`-42.3%`, vs Oracle `6.22 ± 0.35`) |
| **$\mathbb{Z}_2$-SpinFlow on Test-287** (3 seeds) | AUROC **`0.982 ± 0.002`** (vs GFN2-xTB NFOD `0.942`, $p=0.0012$); best-of-4 spin cosine **`0.814 ± 0.003`** (`0.752` single-draw); exact $J_{2c}$ median `7.87 ± 0.13 kcal mol⁻¹` |
| **Deterministic Regression Baseline** (matched 7.10M) | Spin cosine collapses to **`0.380`**; **`0/59 (0.0%)`** broken-symmetry SCF ground-state recovery |
| **Direct Spin-Flow vs Classifier-Gated Mixing** (`RGD1-Clean-500`, `ωB97X-D/def2-SVP`, $n=174$) | Single-branch captures `157/174` (`90.2%`, `79/82` $>5\text{ kcal mol}^{-1}$) with **`-35.6%`** Fock builds (`19.0 vs 29.6`, `1.29×` same-GPU speedup) |
| **Same-Hardware Triple-$\zeta$ Screening** (`B3LYP/def2-TZVP`, $n=24$) | **`1.98–2.31×`** end-to-end speedup (`2.71–4.12×` single-branch) vs full DFT stability verification on identical hardware |
| **MME55 Metalloenzymes** (`58–116` atoms, 9 TSs) | `G-Ext-DIIS` cuts Fock/eval by **`-23.2%`** vs `Prev-density` (`-48.5%` vs `MINAO`); prevents `Cu₂O₂` (`Hc_1_BS_TS1`) divergence (`82.4 vs 11.2`) |
| **Multireference Handoff (`BS-UNO → CASSCF`)** | `-23.1%` macro iterations on `T1x-20` (`26.2 → 20.1`); rescues `6/8` `Classic-16` diradical roots (`+7.03` to `+32.38 kcal mol⁻¹`) |

---

## Repository Layout

```text
.
├── remote_ref/                      # Core Python library (O(3)×Z2 equivariant net, Bochner-SPD, Sella/G-Ext-DIIS, ORCA converter)
├── remote_scripts/                  # GPU/CPU training, database auditing, Sella TS, MME55, MLIP, and CASSCF/NEVPT2 runners
├── scripts/
│   ├── verify_reproducibility.py    # One-command (<10 s CPU) unit-test, theory, and Source Data verification suite
│   ├── build_nmi_figures_and_source_data.py  # Reproduces all 5 manuscript figures (PDF/PNG/SVG) & Source Data Excel/CSVs
│   ├── compile_ncs_v2_master_tables.py       # Aggregates audited JSON/JSONL benchmark logs into master summary tables
│   ├── eval_cheap_baselines_and_stats.py     # GFN2-xTB NFOD/-Gap, RF/GBDT baselines, paired bootstraps & McNemar tests
│   ├── audit_zero_leakage_v2.py              # Reaction-ID and Hill-formula zero-overlap leakage auditor
│   ├── build_rgd1_clean500.py                # Zero-overlap RGD1-Clean-500 benchmark constructor
│   ├── pack_rgd1_all_177k.py                 # Full 176,992-entry RGD1 packing utility
│   ├── render_pymol_ts.py                    # Headless PyMOL studio spin-density isosurface renderer
│   └── verify_all_references.py              # CrossRef/arXiv citation verification utility
├── tests/                           # 9 unit-test modules (equivariance, odd-ODE parity, Bochner-SPD, Sella/G-Ext-DIIS, UNO)
├── source_data/                     # Complete Source Data workbook (Source_Data_Figures_1_to_5.xlsx, 1,196 rows) & CSVs
├── results/                         # Audited per-molecule JSON/JSONL benchmark logs and PyMOL 3D renders
├── models/                          # Per-epoch training metric histories (metrics.json; .pt checkpoints archived on Zenodo)
├── pyproject.toml                   # Package metadata and pytest configuration
├── requirements.txt                 # Core CPU & optional QC/GPU dependencies
├── CITATION.cff                     # Machine-readable citation metadata
└── LICENSE                          # MIT License
```

---

## Quick Verification (< 10 s on Standard CPU)

### 1. Install Core Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run One-Command Reproducibility & Integrity Check

Runs the full CPU unit test suite, verifies exact $O(3)\times\mathbb{Z}_2$ odd-flow parity ($<10^{-6}$), verifies Proposition 1 (`M_AT-SPD` strict positive definiteness vs indefinite distance truncation), validates `source_data/Source_Data_Figures_1_to_5.xlsx` against all 5 CSV files, and cross-checks headline manuscript metrics against the raw audited logs:

```bash
python3 scripts/verify_reproducibility.py
```

### 3. Reproduce All 5 Publication Figures & Source Data from Audited Logs

```bash
python3 scripts/build_nmi_figures_and_source_data.py --out-dir reproduced_figures
```

This generates vector PDF, editable SVG, and 450-dpi PNG versions of Figures 1–5 directly from the audited JSON/JSONL benchmark logs under `results/`.

### 4. Run Unit Tests Directly

```bash
python3 -m pytest tests/ -v
```

*(Note: 37 unit tests run purely on CPU with PyTorch/NumPy/SciPy; 1 additional test module `tests/test_local_frame_wigner.py` automatically runs when `pyscf` is installed.)*

---

## Reproducing Training & Quantum-Chemistry Benchmarks (GPU / Linux)

Full DFT stability audits, Sella transition-state optimizations, and equivariant model training require Linux with PySCF (`>=2.5`), GPU4PySCF, ASE, Sella, and xTB (`GFN2-xTB` baselines). Trained PyTorch model checkpoints (`.pt`), volumetric `.cube` files, and large intermediate `.npz` archives are archived separately via Zenodo (linked upon publication) to keep this repository lightweight.

Key entry points:

- **Equivariant $\mathbb{Z}_2$-SpinFlow training (Bochner-SPD $M_{\mathrm{AT\text{-}SPD}}$)**: `remote_scripts/train_jfit_equivariant.py`
- **Test-287 & OOD single-point SCF gate evaluation**: `remote_scripts/eval_neural_scf_gate.py`, `remote_scripts/bench_omol25_large_ood.py`, `remote_scripts/bench_rost61_atomic_k_corr.py`
- **Database audits (Transition1x, RGD1-Clean-500, RGD1-177k, OMol25)**: `remote_scripts/bench_rgd1_500_gt_audit.py`, `remote_scripts/bench_rgd1_native_b3lyp_tzvp.py`, `remote_scripts/bench_rgd1_top30_wb97mv_tzvpd.py`, `remote_scripts/bench_full_corpus_census.py`, `remote_scripts/bench_omol25_10k_prescreen_hunt.py`
- **Downstream 3-seed PaiNN MLIP curation benchmark**: `remote_scripts/bench_nmi_downstream_mlip.py`
- **Sella trajectories (`T1x-50`, `TRIP50`, `MME55`)**: `remote_scripts/bench_t1x_e2e_v25.py`, `remote_scripts/bench_trip50_full_and_tzvp.py`, `remote_scripts/bench_mme55_clusters.py`
- **Automated `BS-UNO → CASSCF/NEVPT2` handoff**: `remote_scripts/bench_apuks_uno_casscf.py`, `remote_scripts/bench_wave3a_classic16.py`

---

## Acknowledgements

This work was financially supported by the Natural Science Foundation of Hunan Province (2026JJ90007) and the Undergraduate Innovation Training Program of Changsha University of Science and Technology (X202310536080). We thank the developers of PySCF, GPU4PySCF, Sella, and xTB for open-source computational chemistry and machine-learning infrastructure.

---

## Citation

If you use this codebase or benchmark data, please cite our work (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{li2026spinflow,
  title   = {Equivariant spin-flow resolves silent spin-symmetry locking in reactive chemistry},
  author  = {Li, Yang and Yang, Chengyi and Zhou, Fangyuan and Luo, Wenkun and Zhou, Jun},
  journal = {Submitted to Nature Machine Intelligence},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
