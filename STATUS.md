# Repository Status — `smap-da-limits`

**Last updated:** `2026-12-16`

---

## 1. Scientific Question and Manuscript Status

**Scientific question:** Why does 20-member EnKF assimilation of NASA SMAP L3 Enhanced (`SPL3SMP_E`) surface soil moisture into Noah-MP v4.0.1 coupled to HyMAP-2 deliver limited or degraded hydrological skill over semi-arid Northern Morocco (`2016–2020`), and what are the respective roles of wilting-point QC censoring, slow Noah-MP surface drydown, ensemble perturbation recentering, CDF matching, and deep-layer water-budget coupling?

- **Active branch / last pushed commit:** `main` / `b155062` (`2026-12-15`)
- **Manuscript status:** Analysis pipeline and figures are complete and validated (`VALIDATION.md`); `manuscript/` is currently empty (only `.gitkeep`), awaiting manuscript drafting and narrative rewrite around the corrected `fig05` (`DA-CDF`) result and `SIMGM` justification.

---

## 2. Repository Layout

```text
smap-da-limits/
├── configs/        # Centralized path config (paths.yaml with NOAHMP_ROOT) and experiment metadata
├── data/           # Git-ignored frozen reference archive (data/reference/) for 99_reproducibility_check.py
├── docs/           # Scope, experimental config, model code variants, NAMING_MAP.md, data_privacy_abh_policy.md
├── jobs/           # Six SLURM batch scripts and master launcher (run_full_workflow.sh)
├── logs/           # Git-ignored SLURM execution logs
├── manuscript/     # Target folder for manuscript draft and final figure copies (currently empty)
├── results/        # Git-ignored generated CSVs, caches, and 38 PNG figures (main, supplementary, diagnostic)
├── scripts/        # 45 numbered analysis scripts (01–42 incl. 14a/14b) + 99_reproducibility_check.py
├── src/            # Internal Python helper package (path resolution, metrics, I/O)
├── environment.yml # Conda environment specification (postproc_env)
├── PLAN.md         # Study execution plan
└── VALIDATION.md   # Full deliverable reproducibility audit report
```

---

## 3. Dependencies

- **`NOAHMP_ROOT`:** `../../NoahMP_Morocco` (configured in `configs/paths.yaml`, overridable via environment variable)
- **Simulation tag used:** `NoahMP_Morocco` tag **`smap-da-sims-v1`** (commit `a691eb9`)
- **Simulations read (read-only):** `spinup_reference_2005_2015/{SPINUP_OPL,SPINUP_DA}`, `smap_assimilation_2016_2020/{OPL_noirr_2016_2020,DA_nocdf_noirr_2016_2020,DA_cdf_noirr_2016_2020}`, `sensitivity_2017/`, `sensitivity_2018/`, `sensitivity_diag/`, `routing/{output,runoff_remap_180x120,ldt_hymap,stations}`, and LISF source trees (`src/lisf`, `src/lisf_corr`, `src/lisf_nowilt`) for code audits.
- **Reference data read in `NoahMP_Morocco`:** `data/observations/SMAP_SPL3SMP_E`, `data/validation/evapotranspiration/{GLEAM/raw,WaPOR/WaPOR_v3_{AETI,E,T}}`, `data/observations_archive/MODIS_LAI/processed`, `data/forcing/{IMERG/raw,MERRA2}`, `data/land_params/{noahmp401_parms/SOILPARM.TBL,GMIA/gmia_v5_aei_pct.asc}`, and restricted ABH observations (`data/streamflow_clean/{obs_daily.csv,obs_monthly.csv}`, `data/validation/precipitation/stations/ABH_stations_plusziz_and_abhbc.csv`).

---

## 4. Validation (`99_reproducibility_check.py`)

Re-executed on **`2026-12-16`** in `postproc_env` (`PYTHONPATH=src python -B scripts/99_reproducibility_check.py`):

- **Total checked: `156/156` deliverables (`0` missing, `0` unexplained differences):**
  - **Evidence CSV tables (`105/105`):** `61 EXACT_BYTES` + `20 REPRODUCED` (`<= 1e-6`) + `24 DIFF` (all 24 documented as `EXPLAINED DIFFERENCE` in `VALIDATION.md`, e.g., sub-mm `float32` rounding, direct script-05 read, May–June 2018 sensitivity boundary, corrected `14b` upstream catchment summary, freshly rebuilt 2001–2014 precipitation cache).
  - **Manuscript figure data (`13/13`):** `3 EXACT_BYTES` + `3 REPRODUCED` + `7 DIFF/SHAPE_DIFF/PARSE_DIFF` (all 7 documented in `VALIDATION.md`, notably the scientific correction of `fig05` from stale pre-CDF-fix parquet to the corrected NorthMor `DA_cdf_noirr_2016_2020` simulation).
  - **Figures (`38/38` PNG — 9 main, 4 supplementary, 25 diagnostic):** `16 EXACT_PIXELS` + `12 PIXEL_DIFF` + `10 SIZE_DIFF` (matplotlib font/canvas rendering deltas; `42/42` PNG pixel-exact vs pre-rename clean regeneration).
- **Summary output:** `results/caches/reproducibility_check_summary.json` (status matches `VALIDATION.md` with zero regressions).

---

## 5. Key Results (Quantified and Sourced)

1. **Wilting-point QC censoring dominates dry-season SMAP rejections:** On dominant Loam soils (`12,047` pixels, `smcwlt = 0.066 m³/m³`), annual SMAP observation rejection reaches **`40.5%`** under `DA-NoCDF` (`45.6%` MAM, `46.4%` JJA) and remains **`24.4%`** annually (`44.7%` JJA) even after CDF matching; Silt Loam reaches **`100.0%`** rejection in JJA under `DA-NoCDF` (`80.4%` under `DA-CDF`). *(Source: `results/main_figures/fig02_wilting_qc_rejection_fraction_data.csv`)*
2. **Noah-MP dries 2.7× to 6.3× slower than SMAP in spring:** Across `32,645` MAM drydown events on Loam, median surface drydown timescale is **`10.59 d`** in Noah-MP OL versus **`1.76 d`** in SMAP (`ratio = 6.03×`); across fine-to-medium textures (`Sandy Loam` to `Clay Loam`), `tau_OL / tau_SMAP` spans **`2.71×` to `6.27×`** (`34.9×` on Sand). *(Source: `results/main_figures/fig04_spring_drydown_smap_vs_model_data.csv`)*
3. **Corrected `DA-CDF` wets Layer 1 and boosts ET and baseflow (`2016–2020`):** Recomputing `fig05` from the corrected NorthMor `DA_cdf_noirr_2016_2020` run shows `DA-CDF` wets Layer 1 in **`11/12` months** (mean `delta_SMC_L1 = +0.0049 m³/m³`), increases annual ET by **`+54.03 mm/yr`** (vs `−16.71 mm/yr` for `DA-NoCDF`), and increases baseflow by **`+12.80 mm/yr`** — exceeding `DA-NoCDF` (`+10.91 mm/yr`). *(Source: `results/main_figures/fig05_monthly_da_minus_ol_changes_data.csv`)*
4. **Ensemble state perturbations and recentering inject artificial water (`ENS_OPL` vs `ENS_corr`):** `ENS_OPL` combines state perturbations and active recentering (`pert_bias_corr = 1`), yielding a 2018 unclosed water-balance residual of **`−76.36 mm/yr`** over the domain (**`−83.00 mm/yr`** over Lalla Chafia, `ET = 669.53` vs `609.71 mm/yr` in `OL_DAIC`), whereas `ENS_corr` has neither state perturbations nor recentering (`pert_bias_corr = 0`), reducing the residual to **`−4.57 mm/yr`** over the domain (**`+1.48 mm/yr`** over Lalla Chafia, `ET = 606.07 mm/yr`, `Qsb = 97.64` vs `94.35 mm/yr`). The exact share of each internal LIS operation (perturbation, recentering, bounds clipping, midrange reset, EnKF increments) is quantified by the instrumented March 2018 runs (`STATE`: midrange reset **`+18.59 mm`**, recentering **`−10.76 mm`**, net **`−R = +8.26 mm`**; `STATE_noRyu`: midrange reset **`+22.72 mm`**, net **`−R = +22.94 mm`**). *(Sources: `results/water_balance/water_balance_corrected_2018_annual.csv`, `results/streamflow_and_catchments/water_balance_upstream_catchments_annual_summary_2018.csv`, `results/water_balance/march2018_mechanism_budget_da.csv`)*
5. **Observation assimilation degrades Bouregreg daily streamflow KGE in 2018:** At Lalla Chafia (daily annual 2018), `DA_nocdf` vs `ENS_OPL` degrades KGE from **`+0.014` to `−1.795`** (`ΔKGE = −1.809`), and even under corrected recentering (`DA_corr` vs `ENS_corr`), Wet (`Nov–Apr`) KGE drops from **`+0.284` to `−1.074`**; disabling the wilting-point filter (`DA_nocdf_nowilt` vs `DA_nocdf`) changes annual KGE by only `−0.014` (`−1.808` vs `−1.795`). *(Source: `results/streamflow_and_catchments/streamflow_nic_corrected_2018.csv`)*
6. **Corrected upstream groundwater storage change (`Delta_WA_mm`, 2018):** Fixing the indexing artifact in `14b` yields exact agreement with independent flow-partition diagnostics at Lalla Chafia: `Delta_WA_mm = +5.13 mm` (`OL_DAIC`), `+7.75 mm` (`ENS_OPL`), `+3.69 mm` (`ENS_corr`), **`+47.21 mm`** (`DA_nocdf`), **`+47.42 mm`** (`DA_nocdf_nowilt`), and **`+41.69 mm`** (`DA_corr`). *(Source: `results/streamflow_and_catchments/water_balance_upstream_catchments_annual_summary_2018.csv`)*
7. **Noah-MP OL overestimates bare-soil evaporation relative to WaPOR v3 (`2018`):** Across the `5,379` valid domain cells in 2018, `OL_DAIC` simulates `ESoil = 244.50 mm` vs WaPOR `145.41 mm` (`+99.09 mm` bias) while `TVeg = 203.06 mm` vs `215.84 mm` (`−12.78 mm`), lowering the modeled `T / (E+T)` ratio to **`0.454`** vs WaPOR **`0.598`**. *(Source: `results/et_and_vegetation/A1_wapor_et_comparison.csv`)*

---

## 6. Known Issues and Open Points

1. **Manuscript rewrite around corrected `fig05` (`DA-CDF`):** Because the corrected NorthMor `DA_cdf_noirr_2016_2020` simulation reverses the obsolete pre-CDF-fix narrative (`DA-CDF` now wets `θ1` in `11/12` months, `ΔET = +54.03 mm/yr`, `ΔQsb = +12.80 mm/yr > DA-NoCDF +10.91 mm/yr`), all text sections discussing `DA-CDF` must be rewritten around the verified `fig05` table.
2. **Confrontation of `fig05` with `fig08` (ET evaluation vs GLEAM/WaPOR):** The `+54.03 mm/yr` multi-year ET increase under `DA-CDF` must be systematically cross-checked against `fig08` (`results/main_figures/fig08_et_evaluation_gleam_and_wapor_data.csv`), `A6_et_vs_gleam.csv`, and `A6b_et_vs_wapor.csv` to assess whether `DA-CDF` worsens or improves ET bias across wet vs dry years (`2016–2020`).
3. **Justification of `SIMGM` (`opt_run = 1`) as the DA baseline:** Companion study `noahmp-hymap-process-evaluation` (Hydro-eval) showed that `SIMGM` overestimates summer baseflow (`+431% JJAS` at Lalla Chafia) and carries a `−1.9` to `−5.9 mm/yr` `float32` `WA` rounding residual. The manuscript must explicitly justify retaining `SIMGM` for the production DA matrix (LIS default groundwater option, full 2016–2020 continuity) and separate scheme-independent EnKF failure mechanisms (wilting-point QC, perturbation bias, drydown mismatch) from `SIMGM`-specific deep-drainage amplification.
4. **Update `Delta_WA_mm` across all manuscript tables and text:** Ensure every mention of upstream 2018 groundwater storage change uses the corrected `14b` values (`47.21` / `47.42` / `41.69 mm` at Lalla Chafia) rather than pre-fix drafts.
5. **Technical notes:** `data/reference/` intentionally retains the frozen `smap-da-sims-v1` pre-fix baseline for audit traceability (explaining the 24 CSV + 7 figdata `EXPLAINED DIFFERENCE` entries); `scripts/22_precipitation_forcing_evaluation.py` is sensitive to transient Lustre I/O slowdowns; `manuscript/` is still empty.

---

## 7. Next Steps

1. **[Immediate]** Reconcile `fig05` (`DA-CDF` wetting, `+54.0 mm/yr ET`, `+12.8 mm/yr Qsb`) with `fig08` / `A6` ET evaluations and update all draft `Delta_WA_mm` values.
2. **[Co-authors — Jawairia & team hydrologist]** Lock the `SIMGM` justification referencing Hydro-eval and finalize the narrative boundary between `smap-da-limits` (failure of generic CDF matching) and `smap-attributable-rescaling` (Rescaling).
3. **[Depends on Hydro-eval / Augusto Getirana]** Confirm whether the `HyMAP-2 L0` routing invariance supplementary discussion needs wording updates after Augusto's review.
4. **[Manuscript preparation]** Populate `manuscript/` with final figures and text, and run a final ABH compliance audit before submission.

---

## 8. Data Restrictions (ABH)

Governed by [`docs/data_privacy_abh_policy.md`](docs/data_privacy_abh_policy.md):
- **Strictly restricted (HPC read-only, never in Git or shared files):** ABH daily/monthly streamflow (`obs_daily.csv`, `obs_monthly.csv`) and ABH rain-gauge series (`ABH_stations_plusziz_and_abhbc.csv`).
- **Allowed in Git / external sharing:** Dimensionless scores (`KGE`, `NSE`, `r`, `NIC`, `PBIAS` alone without `Qsim`), model-vs-model water-budget deltas, and open satellite comparisons (`SMAP`, `GLEAM`, `WaPOR`, `MODIS LAI`).
