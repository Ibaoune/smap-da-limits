# Limited Hydrological Benefit of SMAP Soil Moisture Assimilation in Noah-MP over Northern Morocco (`smap-da-limits`)

Reproducible analysis repository investigating why EnKF assimilation of SMAP L3 Enhanced (`SPL3SMP_E`) surface soil moisture in Noah-MP 4.0.1 coupled to HyMAP-2 delivers limited or contrasting hydrological impacts across northern Morocco (`2016-2020`, with mechanistic process diagnostics in `2017` and `2018`).

## 1. Scientific Question and Key Mechanisms

This repository reproduces the quantitative evidence and manuscript figures addressing five linked mechanisms:

1. **Slow model drydown:** Noah-MP open-loop surface soil moisture dries substantially more slowly than uncensored SMAP retrievals during spring drydowns, producing persistent negative innovations.
2. **Wilting-point QC censoring:** Standard LIS quality control (`smobs - smcwlt < 0.02`) rejects dry SMAP observations in semi-arid climates, introducing a wet-biased observation selection effect in unrescaled assimilation (`DA-NoCDF`).
3. **Ensemble perturbation and recentering artifacts:** Production soil moisture state perturbations combined with hardcoded perturbation bias correction (`pert_bias_corr = 1`) alter surface fluxes and internal water balance independently of SMAP observations.
4. **Written vs. budget-inferred increments and vertical decoupling:** Archived four-layer EnKF increments diverge markedly from the effective water-mass adjustment inferred from terrestrial water-balance closure, while summer surface drying decouples Layer 1 from deeper soil layers.
5. **Downstream ET and streamflow trade-offs:** Apparent ET bias reductions against WaPOR (version 3) in wet years (2018) mask compensating errors between soil evaporation and transpiration, reverse in dry years (2019-2020), and degrade routed streamflow at Bouregreg gauges.

See [`docs/study_scope_and_boundaries.md`](docs/study_scope_and_boundaries.md), [`docs/experimental_configuration.md`](docs/experimental_configuration.md), and [`docs/model_code_variants.md`](docs/model_code_variants.md).

## 2. Link to Simulation Repository

All raw LIS / Noah-MP / HyMAP-2 simulation outputs and static inputs are read in **read-only** mode from `NoahMP_Morocco` (pinned to simulation tag **`smap-da-sims-v1`**). No simulation files are modified or duplicated inside this repository.

## 3. Repository Layout

```text
smap-da-limits/
├── README.md
├── PLAN.md
├── VALIDATION.md
├── environment.yml
├── configs/
│   ├── paths.yaml            # Portable relative paths (NOAHMP_ROOT / P1_DATA overrides)
│   └── experiments.yaml      # Experiments, periods, stations, thresholds
├── src/smap_da_limits/       # Shared path resolver and write-safety guard
├── scripts/                  # Numbered analysis & plotting workflow (01..42, 99)
├── jobs/                     # SLURM post-processing jobs + run_full_workflow.sh
├── docs/                     # Policy, naming map, code variants, configuration notes
├── manuscript/               # Reserved for final validated manuscript figures
├── results/                  # Git-ignored: regenerated caches, tables, figures
├── logs/                     # Git-ignored: SLURM logs
└── data/                     # Git-ignored: local reference tables, figures, and routing streamflow caches
```

## 4. Reproduction Steps

1. **Environment:** Create or activate the Conda environment recorded in `environment.yml` (`postproc_env`, Python 3.11).
2. **Paths:** By default, `configs/paths.yaml` resolves `NOAHMP_ROOT` as `../../NoahMP_Morocco`. Override via `export NOAHMP_ROOT=/path/to/NoahMP_Morocco` or a git-ignored `configs/paths.local.yaml`.
3. **Full workflow on SLURM:**
   ```bash
   bash jobs/run_full_workflow.sh
   ```
   This submits 6 chained post-processing jobs (`1 node`, `<= 4 h` each) writing strictly into `results/` and `logs/`.
4. **Reproducibility check:**
   ```bash
   python scripts/99_reproducibility_check.py
   ```
   Compares regenerated CSV tables (`rel_tol <= 1e-6`) and PNG figures against the local reference archive in `data/reference/` (copied from `NoahMP_Morocco` tag `smap-da-sims-v1`; see `VALIDATION.md`).

## 5. Execution Order and Script Inventory

| Stage | Scripts | Outputs (`results/`) |
|---|---|---|
| **I. Core caches & drydown/QC** | `01_build_monthly_pixel_dataset.py`, `02_extract_smap_drydown_and_censorship.py`, `03_qc_wilting_selection_bias.py`, `04_experiment_definitions_and_obs_counts.py` | `caches/`, `drydown_and_qc/` |
| **II. Water balance & perturbation budget** | `05_water_balance_2018.py`, `06_water_balance_2017_comparison.py`, `07_perturbation_bias_correction_test_march2018.py`, `08_mechanism_budget_ensemble_march2018.py`, `09_mechanism_budget_assimilation_march2018.py` | `water_balance/` |
| **III. ET, streamflow & spread diagnostics** | `10_et_evaluation_by_texture_2018.py`, `11_et_evaluation_gleam_wapor_2018.py`, `12_streamflow_and_upstream_diagnostics_2018.py`, `13_streamflow_metrics_and_nic_2018.py`, `14a_upstream_catchments_base_water_balance_2018.py`, `14_upstream_catchments_water_balance_2018.py`, `14b_upstream_catchments_annual_summary_2018.py`, `15_upstream_catchments_innovations_and_increments.py`, `16_highfreq_applied_vs_archived_increments.py`, `17_normalized_innovations_and_ensemble_spread.py` | `et_and_vegetation/`, `streamflow_and_catchments/`, `increments_and_spread/` |
| **IV. Process closure diagnostics** | `18_vegetation_and_et_partitioning.py` .. `29_interannual_increments_and_wapor_reconciliation.py` | `et_and_vegetation/`, `streamflow_and_catchments/`, `precipitation_forcing/`, `drydown_and_qc/`, `increments_and_spread/`, `interannual/`, `supplementary_figures/` |
| **V. Manuscript figures & check** | `30_fig02_wilting_qc_rejection_fraction.py` .. `42_figS04_lalla_chafia_innovations_and_baseflow.py`, `99_reproducibility_check.py` | `main_figures/`, `supplementary_figures/` |

Full legacy-to-functional provenance mapping is recorded in [`docs/NAMING_MAP.md`](docs/NAMING_MAP.md).

## 6. Restricted ABH Hydrometric and Rainfall Data Policy

In-situ daily streamflow and rain-gauge observations provided by the Moroccan Hydraulic Basin Agencies (ABH) are **strictly restricted** and are **never tracked in git** (nor are observed means, peaks, volumes, zero-flow counts, hydrographs, or invertible simulated-flux/PBIAS pairs). See [`docs/data_privacy_abh_policy.md`](docs/data_privacy_abh_policy.md) and `.gitignore`. Only dimensionless performance scores (e.g., KGE, NSE, r, alpha, beta) may appear in tracked documentation.
