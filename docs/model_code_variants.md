# Model Source Code Variants and Patches

This document records the LISF 7.5 / Noah-MP 4.0.1 source-code variants compiled and executed in `NoahMP_Morocco` (tag `smap-da-sims-v1`) to isolate specific data assimilation and perturbation mechanisms.

## 1. Summary of Source Trees in `NoahMP_Morocco/src/`

| Source Tree | Git Status in `NoahMP_Morocco` | Modified Files Relative to `src/lisf` | Scientific Purpose | Experiments Using Binary |
|---|---|---|---|---|
| `src/lisf` | **Tracked** (7,758 files) | Baseline LISF 7.5 + `patches/lisf_hymap1_fixes.patch` | Production open-loop, ensemble, DA-NoCDF, DA-CDF, and HyMAP-2 routing (`pert_bias_corr=1` hardcoded at `LIS_readConfig.F90:793`; wilting-point QC active at `noahmp401_qc_soilmobs.F90:272`). | `OPL`, `OL_DAIC`, `ENS_OPL`, `DA_nocdf`, `DA_cdf`, all HyMAP-2 `linres=0` runs |
| `src/lisf_nowilt` | **Untracked** (reproducible from `src/lisf` + tracked patch) | `lis/surfacemodels/land/noahmp.4.0.1/da_soilm/noahmp401_qc_soilmobs.F90` | Disables the wilting-point observation rejection check (`smobs(t) - smcwlt_obs(t) < 0.02`) while keeping production perturbations unchanged. | `DA_nocdf_nowilt_2018`, `DA_nocdf_nowilt_2017` |
| `src/lisf_ryu` | **Untracked** (reproducible from `src/lisf` + tracked patch) | `lis/core/LIS_readConfig.F90` | Restores reading `pert_bias_corr` from `lis.config` instead of forcing `pert_bias_corr = 1` (Ryu et al. perturbation bias correction toggle). | `ENS_STATE_201803_noRyu`, `ENS_FORC_201803_noRyu` |
| `src/lisf_corr` | **Untracked** (reproducible from `src/lisf` + both tracked patches) | `lis/core/LIS_readConfig.F90`, `lis/surfacemodels/land/noahmp.4.0.1/da_soilm/noahmp401_qc_soilmobs.F90` | Combines both fixes: disables wilting-point QC censoring and allows `pert_bias_corr = 0` via `lis.config` (used with state perturbations disabled). | `ENS_corr_2018`, `DA_corr_2018` |
| `src/lisf_diag` | **Untracked** (reproducible from `src/lisf` + tracked patch `patches/lisf_mech_diag.patch`) | `lis/core/LIS_lsmMod.F90`, `lis/core/LIS_mech_diagMod.F90` (added), `lis/core/LIS_readConfig.F90`, `lis/dataassim/algorithm/ensrf/ensrf_Mod.F90`, `lis/surfacemodels/land/noahmp.4.0.1/da_soilm/noahmp401_qcsoilm.F90`, `noahmp401_setsoilm.F90` | Adds online step-by-step water-budget instrumentation (`LIS_mech_diagMod`) logging exact water changes across perturbation, Ryu recentering, QC clipping, midrange clamping, and `setsoilm` updates. | March 2018 mechanistic closure runs (`diag_mech/ENS_*`, `DA_nocdf_201803_diag`, `DA_cdf_201803_diag`) |
| `src/lisf_diag_corr` | **Untracked** (reproducible from `src/lisf` + tracked patch `patches/lisf_mech_diag_corr.patch`) | Same 6 files as `src/lisf_diag` + `noahmp401_qc_soilmobs.F90` | Combines `LIS_mech_diagMod` instrumentation with the `nowilt` QC patch for exact March 2018 budget closure of `DA_corr`. Validated against production `DA_corr_2018` to machine precision (mean `SoilMoist_tavg` diff `3.0e-7 m3/m3`). | `diag_mech/DA_corr_201803_diag` |

## 2. Tracked Patch Files in `NoahMP_Morocco`

Five patch files are **tracked by git** in `NoahMP_Morocco` (after commit A):
1. `patches/lisf_hymap1_fixes.patch` — HyMAP routing fixes applied to the baseline LISF 7.5 tree.
2. `patches/lisf_nowilt_qc_wilting.patch` — Comments out the `smobs - smcwlt_obs < 0.02` observation screening block in `noahmp401_qc_soilmobs.F90`.
3. `lis_pert_bias_corr_read_config.patch` (stored in `NoahMP_Morocco`; exact legacy path recorded in `docs/NAMING_MAP.md`) — Restores reading `Use bias correction for perturbations:` (`pert_bias_corr`) from `lis.config` in `LIS_readConfig.F90`.
4. `patches/lisf_mech_diag.patch` — Diff (`6` files, `22,629` bytes, no `Makefile`/header changes) from `src/lisf` to `src/lisf_diag` (`LIS_mech_diagMod.F90` instrumentation + config-driven `pert_bias_corr`). Verified clean apply (`patch -p1`) with zero residual diff against `src/lisf_diag`.
5. `patches/lisf_mech_diag_corr.patch` — Diff (`7` files, `23,579` bytes, no `Makefile`/header changes) from `src/lisf` to `src/lisf_diag_corr` (same `6` files plus `noahmp401_qc_soilmobs.F90` wilting-point QC disable). Verified clean apply (`patch -p1`) with zero residual diff against `src/lisf_diag_corr`.

## 3. Reproducibility Notes

- All five untracked build directories (`src/lisf_nowilt`, `src/lisf_ryu`, `src/lisf_corr`, `src/lisf_diag`, `src/lisf_diag_corr`) are now **100% reproducible** from the git-tracked baseline `src/lisf` by applying the tracked patches above (`patch -p1`).
