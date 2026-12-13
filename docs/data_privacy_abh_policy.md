# ABH Hydrometric & Station Data Privacy Policy

**Scope:** `smap-da-limits` and `NoahMP_Morocco` (Agences de Bassin Hydraulique — ABH Bouregreg & Chaouia, ABH Sebou, and associated Moroccan station records).
**Reference:** Adapted from `NoahMP_Morocco/docs/DATA_PRIVACY_ABH_POLICY.md` (7 December 2026).

---

## 1. Guiding Principle

Observed hydrometric and meteorological station series provided by Moroccan River Basin Agencies (ABH — daily, monthly, raw, or cleaned) **must not be redistributed without explicit written authorization from the ABH**. They remain stored **exclusively on the HPC** (outside Git repositories and outside shareable archives).

---

## 2. Data Classification and Version-Control Rules

| Class | Content | Public/Private Git | Shareable Archive | HPC Local Storage |
| :--- | :--- | :---: | :---: | :---: |
| **Class A — Strictly Restricted** | Raw or cleaned station series (`streamflow_data/`, `streamflow_clean/`, `obs_daily.csv`, `obs_monthly.csv`, `ABH_stations_*.csv`, any CSV containing observed daily/monthly discharge or station rainfall) | **Forbidden** | **Forbidden** | Allowed (restricted) |
| **Class B — Reconstructible Derived Tables** | Event tables (observed peaks, peak dates, volumes), recession tables (observed start/end discharge, observed recession constants), FDC observed curves, station/annual tables exposing observed means, quantiles, zero-flow counts, thresholds, **or any algebraically invertible pair** *(e.g. simulated mean + percentage bias, simulated peak + peak relative error)* | **Forbidden** *(unless explicit ABH approval)* | **Forbidden** | Allowed (git-ignored `results/`) |
| **Class C — Shareable Model Outputs & Dimensionless Scores** | Simulated fluxes and states (`P`, `ET`, `Qs`, `Qsb`, `SM1–SM4`, `LAI`, water budgets, audited restarts), dimensionless skill scores (`KGE`, `NSE`, `r`, `alpha`, `beta`, `PBIAS_pct` **alone** without paired `Qsim`), scripts, configurations, and model-only or aggregate-score figures | **Allowed** | **Allowed** | Allowed |

*Cross-file anti-reconstruction rule:* Before committing or sharing any set of files, verify that **no combination of two distinct files** allows reconstructing observed values (`Qobs = Qsim / (1 + PBIAS/100)` or `Qobs_peak = Qsim_peak / (1 + Err_peak/100)`).

*Figures:*
- Allowed outside restricted archives: simulated flux/state maps, water budgets, increment diagnostics, dimensionless skill bar plots.
- Restricted (never committed to Git): observed station hydrographs and observed flow-duration curves.

*Markdown documents and reports:* Never include observed ABH streamflow or station precipitation values (means, peaks, volumes, recession constants, zero-flow day counts, or invertible simulated/PBIAS pairs) in any Git-tracked file. Dimensionless skill metrics are permitted.

---

## 3. Repository Enforcement Rules

1. **Strict `.gitignore` separation:** `results/`, `logs/`, `data/`, and all tabular/figure/NetCDF/Parquet/NPZ extensions (`*.csv`, `*.tsv`, `*.png`, `*.pdf`, `*.svg`, `*.nc`, `*.npz`, `*.parquet`) are ignored by Git.
2. **Explicit `git add` only:** Never run `git add -A` or add entire output directories; add only validated lists of code, config, and documentation files.
3. **Manuscript Data Availability Statement:** State that observed ABH hydrometric and station records are access-restricted and must be requested directly from the respective River Basin Agencies; only analysis code, simulation configurations, and dimensionless evaluation scores are shared.
