# Naming Map and Provenance Table (`smap-da-limits`)

This file is the **single authoritative cross-reference** between legacy internal names in `NoahMP_Morocco` / `smap-xai-audit` and the functional, phase-code-free names adopted in `smap-da-limits`.

**Simulation Repository Reference:** `NoahMP_Morocco` (tag `smap-da-sims-v1`, branch `hydro-ref-hymap3`).

---

## 1. Scripts Mapping (Origin -> New Functional Name)

| New Script (`scripts/`) | Original Script Path | Notes on Changes |
|---|---|---|
| `01_build_monthly_pixel_dataset.py` | *(New; replaces stale `To_rm/data/processed/monthly_pixel_dataset_2016_2020_static.parquet`)* | Aggregates monthly pixel states, fluxes, and increments directly from `NoahMP_Morocco` `OPL`, `DA-NoCDF`, and corrected `DA-CDF` outputs into `results/caches/`. |
| `02_extract_smap_drydown_and_censorship.py` | `smap-xai-audit/scripts/audits/drydown_point1.py` + `drydown_point1_uncensored.py` | Refactored to read `OPL` `LIS_HIST`, `DA-NoCDF`/`DA-CDF` `DAOBS`, `SOILPARM.TBL`, and `GLEAM` directly from `NOAHMP_ROOT`; also computes `tau_class_medians_with_ci.csv`. |
| `03_qc_wilting_selection_bias.py` | `smap-xai-audit/scripts/audits/selection_test_e5.py` | Refactored to read `OPL`/`DA-NoCDF` `LIS_HIST` directly from `NOAHMP_ROOT` and caches from script 02. |
| `04_experiment_definitions_and_obs_counts.py` | `NoahMP_Morocco/paper1/scripts/build_experiment_definitions.py` | Paths via `paths.yaml`; writes to `results/drydown_and_qc/`. |
| `05_water_balance_2018.py` | `NoahMP_Morocco/paper1/scripts/step1_water_balance_corrected_2018.py` | Paths via `paths.yaml`; writes to `results/water_balance/`. |
| `06_water_balance_2017_comparison.py` | `NoahMP_Morocco/paper1/scripts/step12_correct_water_balance_2017.py` | Paths via `paths.yaml`; writes to `results/water_balance/`. |
| `07_perturbation_bias_correction_test_march2018.py` | `NoahMP_Morocco/paper1/scripts/c1_compute_march2018_ryu_test.py` | Removes legacy `smap-xai-audit` CSV shortcut; computes all 7 March 2018 runs directly from `NoahMP_Morocco` `sensitivity_2018/`. |
| `08_mechanism_budget_ensemble_march2018.py` | `NoahMP_Morocco/paper1/scripts/step2_compute_mechanism_budget_v2.py` | Paths via `paths.yaml`; writes to `results/water_balance/`. |
| `09_mechanism_budget_assimilation_march2018.py` | `NoahMP_Morocco/paper1/scripts/step10_mechanism_budget_da_corrected.py` | Paths via `paths.yaml`; writes to `results/water_balance/`. |
| `10_et_evaluation_by_texture_2018.py` | `NoahMP_Morocco/paper1/scripts/c2_evaluate_et.py` | Paths via `paths.yaml`; writes to `results/et_and_vegetation/`. |
| `11_et_evaluation_gleam_wapor_2018.py` | `NoahMP_Morocco/paper1/scripts/step3_et_evaluation_corrected_2018.py` | Paths via `paths.yaml`; writes to `results/et_and_vegetation/`. |
| `12_streamflow_and_upstream_diagnostics_2018.py` | `NoahMP_Morocco/paper1/scripts/c1_verify_lalla_chafia_streamflow.py` | Paths via `paths.yaml`; strips observed ABH number from legacy docstring; adds `linres1_vs_linres0` extraction from `DA_nocdf_2016_2020` vs `DA_nocdf_linres0_2016_2020`. |
| `13_streamflow_metrics_and_nic_2018.py` | `NoahMP_Morocco/paper1/scripts/step4_streamflow_metrics_corrected_2018.py` | Paths via `paths.yaml`; writes to `results/streamflow_and_catchments/`. |
| `14a_upstream_catchments_base_water_balance_2018.py` | `NoahMP_Morocco/paper1/scripts/calc_catchment_water_balance_v2.py` | Paths via `paths.yaml`; computes area-weighted 2018 monthly water balance for the 6 base runs (`OPL`, `OL_DAIC`, `ENS_OPL`, `DA_nocdf`, `DA_cdf`, `DA_nocdf_nowilt`). |
| `14_upstream_catchments_water_balance_2018.py` | `NoahMP_Morocco/paper1/scripts/step5_upstream_catchments_corrected_2018.py` | Paths via `paths.yaml`; appends `ENS_corr` and `DA_corr` to `water_balance_upstream_catchments_2018.csv` (`192x17`). |
| `14b_upstream_catchments_annual_summary_2018.py` | `NoahMP_Morocco/paper1/scripts/step13_upstream_catchments_da_corr.py` | Paths via `paths.yaml`; aggregates the 8-run monthly table and adds `Delta_WA_mm` from restarts (`16x17` annual summary). |
| `15_upstream_catchments_innovations_and_increments.py` | `NoahMP_Morocco/paper1/scripts/step13_complete_innov_incr.py` | Paths via `paths.yaml`; restores `area_180`-weighted projection and executes after `14` so all `104` rows (including `Sidi Jabeur / DA_corr`) are preserved. |
| `16_highfreq_applied_vs_archived_increments.py` | `NoahMP_Morocco/paper1/scripts/step4_applied_vs_archived_increments.py` | Paths via `paths.yaml`; writes to `results/increments_and_spread/`. |
| `17_normalized_innovations_and_ensemble_spread.py` | `NoahMP_Morocco/paper1/scripts/step5_lot3_analyses.py` | Removes legacy `smap-xai-audit` read; reads ENS monthly residual from script 05 output; writes to `results/increments_and_spread/`. |
| `18_vegetation_and_et_partitioning.py` | `NoahMP_Morocco/paper1/scripts/step_a1_vegetation_et_partition.py` | Paths via `paths.yaml`; writes tables to `results/et_and_vegetation/` and figures to `results/supplementary_figures/`. |
| `19_vegetation_control_and_layer_diagnostics.py` | `NoahMP_Morocco/paper1/scripts/step_a1b_corrections_and_layer_diagnostic.py` | Paths via `paths.yaml`; writes to `results/et_and_vegetation/` and `results/supplementary_figures/`. |
| `20_soil_to_streamflow_diagnostics.py` | `NoahMP_Morocco/paper1/scripts/step_a2_soil_to_streamflow.py` | Paths via `paths.yaml`; writes to `results/streamflow_and_catchments/` and `results/supplementary_figures/`. |
| `21_catchment_water_balance_and_peak_timing.py` | `NoahMP_Morocco/paper1/scripts/step_a2b_water_balance_corrections.py` | Paths via `paths.yaml`; writes to `results/streamflow_and_catchments/` and `results/supplementary_figures/`. |
| `22_precipitation_forcing_evaluation.py` | `NoahMP_Morocco/paper1/scripts/step_a3_precipitation_evaluation.py` | Reads copied station CSV in `NOAHMP_ROOT/data/validation/precipitation/stations/`; caches in `results/caches/`; writes to `results/precipitation_forcing/` and `results/supplementary_figures/`. |
| `23_soil_hydraulics_drydown_and_groundwater.py` | `NoahMP_Morocco/paper1/scripts/step_a4_soil_hydraulics_drydown_groundwater.py` | Reads script-02 cache in `results/caches/`; writes to `results/drydown_and_qc/` and `results/supplementary_figures/`. |
| `24_drydown_robustness_and_groundwater_budget.py` | `NoahMP_Morocco/paper1/scripts/step_a4b_provenance_robustness_groundwater.py` | Reads script-02 cache in `results/caches/`; writes to `results/drydown_and_qc/` and `results/supplementary_figures/`. |
| `25_written_vs_applied_increments_budget.py` | `NoahMP_Morocco/paper1/scripts/step_a4c_increments_and_groundwater.py` | Paths via `paths.yaml`; writes to `results/increments_and_spread/` and `results/supplementary_figures/`. |
| `26_irrigation_and_observation_screening.py` | `NoahMP_Morocco/paper1/scripts/step_a5_irrigation_and_obs_screening.py` | Reads script-02 cache in `results/caches/`; writes to `results/drydown_and_qc/` and `results/supplementary_figures/`. |
| `27_soil_state_increment_gap_and_screening.py` | `NoahMP_Morocco/paper1/scripts/step_a5b_soil_state_and_screening_corrections.py` | Paths via `paths.yaml`; writes to `results/increments_and_spread/` and `results/supplementary_figures/`. |
| `28_interannual_variability_2016_2020.py` | `NoahMP_Morocco/paper1/scripts/step_a6_interannual_variability.py` | Paths via `paths.yaml`; writes to `results/interannual/` and `results/supplementary_figures/`. |
| `29_interannual_increments_and_wapor_reconciliation.py` | `NoahMP_Morocco/paper1/scripts/step_a6b_corrections_increments_and_wapor.py` | Paths via `paths.yaml`; writes to `results/interannual/`. |
| `30_fig02_wilting_qc_rejection_fraction.py` | `NoahMP_Morocco/paper1/scripts/fig_02.py` | Paths via `paths.yaml`; reads script-02 outputs; writes `results/main_figures/fig02_*`. |
| `31_fig03_wilting_qc_selection_bias.py` | `NoahMP_Morocco/paper1/scripts/fig_03.py` | Paths via `paths.yaml`; reads script-03 outputs; writes `results/main_figures/fig03_*`. |
| `32_fig04_spring_drydown_smap_vs_model.py` | `NoahMP_Morocco/paper1/scripts/fig_04.py` | Paths via `paths.yaml`; reads script-02 outputs; writes `results/main_figures/fig04_*`. |
| `33_fig05_monthly_da_minus_ol_changes.py` | `NoahMP_Morocco/paper1/scripts/fig_05.py` | Paths via `paths.yaml`; reads script-01 parquet; writes `results/main_figures/fig05_*`. |
| `34_fig06_wilting_filter_ablation_2018.py` | `NoahMP_Morocco/paper1/scripts/fig_06.py` | Paths via `paths.yaml`; reads script-10 output; writes `results/main_figures/fig06_*`. |
| `35_fig07_water_balance_and_perturbation_mechanisms.py` | `NoahMP_Morocco/paper1/scripts/fig_07.py` | Paths via `paths.yaml`; reads scripts 05-09 outputs; writes `results/main_figures/fig07_*`. |
| `36_fig08_et_evaluation_gleam_and_wapor.py` | `NoahMP_Morocco/paper1/scripts/fig_08.py` | Paths via `paths.yaml`; reads script-11 outputs; writes `results/main_figures/fig08_*`. |
| `37_fig09_streamflow_response_hymap2_2018.py` | `NoahMP_Morocco/paper1/scripts/fig_09.py` | Paths via `paths.yaml`; reads scripts 12-13 outputs; writes `results/main_figures/fig09_*`. |
| `38_fig10_production_vs_corrected_system_2018.py` | `NoahMP_Morocco/paper1/scripts/fig_10.py` | Paths via `paths.yaml`; reads scripts 05 & 11 outputs; writes `results/main_figures/fig10_*`. |
| `39_figS01_bouregreg_baseflow_and_routing_invariance.py` | `NoahMP_Morocco/paper1/scripts/fig_Sa.py` | Paths via `paths.yaml`; reads script-01 parquet & script-12 tables; writes `results/supplementary_figures/figS01_*`. |
| `40_figS02_highfreq_applied_vs_archived_increments.py` | `NoahMP_Morocco/paper1/scripts/fig_Sb.py` | Paths via `paths.yaml`; reads script-16 outputs; writes `results/supplementary_figures/figS02_*`. |
| `41_figS03_normalized_innovations_and_spread.py` | `NoahMP_Morocco/paper1/scripts/fig_Sc.py` | Paths via `paths.yaml`; reads script-17 outputs; writes `results/supplementary_figures/figS03_*`. |
| `42_figS04_lalla_chafia_innovations_and_baseflow.py` | `NoahMP_Morocco/paper1/scripts/fig_Sd.py` | Paths via `paths.yaml`; reads scripts 14-15 outputs; writes `results/supplementary_figures/figS04_*`. |
| `99_reproducibility_check.py` | *(New)* | Compares regenerated tables and figures against the local reference archive in `data/reference/{tables,figures}/` (copied from `NoahMP_Morocco` tag `smap-da-sims-v1`). |

---

## 2. Manuscript Figures Mapping (Original -> New)

| Original (`NoahMP_Morocco/paper1/figures/`) | New (`results/`) |
|---|---|
| `fig_02.png` / `fig_02_data.csv` | `main_figures/fig02_wilting_qc_rejection_fraction.png` / `_data.csv` |
| `fig_03.png` / `fig_03_data.csv` | `main_figures/fig03_wilting_qc_selection_bias.png` / `_data.csv` |
| `fig_04.png` / `fig_04_data.csv` | `main_figures/fig04_spring_drydown_smap_vs_model.png` / `_data.csv` |
| `fig_05.png` / `fig_05_data.csv` | `main_figures/fig05_monthly_da_minus_ol_changes.png` / `_data.csv` |
| `fig_06.png` / `fig_06_data.csv` | `main_figures/fig06_wilting_filter_ablation_2018.png` / `_data.csv` |
| `fig_07.png` / `fig_07_data.csv` | `main_figures/fig07_water_balance_and_perturbation_mechanisms.png` / `_data.csv` |
| `fig_08.png` / `fig_08_data.csv` | `main_figures/fig08_et_evaluation_gleam_and_wapor.png` / `_data.csv` |
| `fig_09.png` / `fig_09_data.csv` | `main_figures/fig09_streamflow_response_hymap2_2018.png` / `_data.csv` |
| `fig_10.png` / `fig_10_data.csv` | `main_figures/fig10_production_vs_corrected_system_2018.png` / `_data.csv` |
| `fig_Sa.png` / `fig_Sa_data.csv` | `supplementary_figures/figS01_bouregreg_baseflow_and_routing_invariance.png` / `_data.csv` |
| `fig_Sb.png` / `fig_Sb_data.csv` | `supplementary_figures/figS02_highfreq_applied_vs_archived_increments.png` / `_data.csv` |
| `fig_Sc.png` / `fig_Sc_data.csv` | `supplementary_figures/figS03_normalized_innovations_and_spread.png` / `_data.csv` |
| `fig_Sd.png` / `fig_Sd_data.csv` | `supplementary_figures/figS04_lalla_chafia_innovations_and_baseflow.png` / `_data.csv` |

---

## 3. Process-Diagnostic Figures Mapping (Original -> New)

| Original (`NoahMP_Morocco/paper1/figures/`) | New (`results/supplementary_figures/`) |
|---|---|
| `A1_delta_lai_monthly.png` | `diag_lai_delta_monthly.png` |
| `A1_et_partitioning_contrasts.png` | `diag_et_partitioning_contrasts.png` |
| `A1_lai_bias_map_2018.png` | `diag_lai_bias_map_2018.png` |
| `A1_wapor_direction_of_change.png` | `diag_wapor_direction_of_change.png` |
| `A1b_lai_control_modis_vs_ens_corr_2018.png` | `diag_lai_control_modis_vs_ens_corr_2018.png` |
| `A2_flow_partition_bars.png` | `diag_flow_partition_bars.png` |
| `A2_rainfall_events_scatter.png` | `diag_rainfall_events_scatter.png` |
| `A2_streamflow_hydrographs_2018.png` | `diag_streamflow_hydrographs_2018.png` |
| `A3_2018_hydro_season_forcing_comparison.png` | `diag_precip_forcing_2018_hydro_season.png` |
| `A3_lag_correlation_summary.png` | `diag_precip_lag_correlation_summary.png` |
| `A3_metrics_by_basin_and_elevation.png` | `diag_precip_metrics_by_basin_and_elevation.png` |
| `A3_stations_map_elevation_basins.png` | `diag_precip_stations_map_elevation_basins.png` |
| `A4_drydown_tau_distribution_by_texture.png` | `diag_drydown_tau_distribution_by_texture.png` |
| `A4_drydown_tau_seasonal_and_basins.png` | `diag_drydown_tau_seasonal_and_basins.png` |
| `A4_groundwater_dynamics_2018.png` | `diag_groundwater_dynamics_2018.png` |
| `A4_smap_retrievals_vs_soil_limits.png` | `diag_smap_retrievals_vs_soil_limits.png` |
| `A4b_cache_vs_direct_comparison.png` | `diag_drydown_cache_vs_direct_comparison.png` |
| `A4b_drydown_robustness_curves.png` | `diag_drydown_robustness_curves.png` |
| `A4b_dynamic_range_distributions.png` | `diag_dynamic_range_distributions.png` |
| `A4b_groundwater_recharge_budget.png` | `diag_groundwater_recharge_budget.png` |
| `A4c_written_vs_applied.png` | `diag_increments_written_vs_applied.png` |
| `A5_omf_jja_map.png` | `diag_omf_jja_map.png` |
| `A5b_gap_by_theta1.png` | `diag_increment_gap_by_surface_soil_moisture.png` |
| `A6_annual_contrasts.png` | `diag_interannual_contrasts_2016_2020.png` |
| `A6_kge_by_year.png` | `diag_interannual_streamflow_kge_2016_2020.png` |

---

## 4. Documentation Mapping

| New Document (`docs/`) | Original Source(s) |
|---|---|
| `docs/data_privacy_abh_policy.md` | `NoahMP_Morocco/docs/DATA_PRIVACY_ABH_POLICY.md` |
| `docs/model_code_variants.md` | Synthesized from `NoahMP_Morocco/src/lisf*`, `patches/`, `paper1/patches/`, `paper1/SOURCES.md` |
| `docs/experimental_configuration.md` | Synthesized from `NoahMP_Morocco/paper1/INVENTORY.md` & `docs/configuration_presentation/01–05` (ABH-free) |
| `docs/study_scope_and_boundaries.md` | Synthesized from `NoahMP_Morocco/docs/P1_P3_SCIENTIFIC_BOUNDARIES.md` (ABH-free) |
| `docs/NAMING_MAP.md` | New provenance table |

Excluded from git (contain observed ABH discharge/rainfall statistics): `P1_SCIENTIFIC_CLOSURE.md`, `P1_EVIDENCE_MATRIX.md`, `REPORT_A*.md`, `REPORT_FINAL*.md`, `REPORT_LOT*.md`, `REPORT_NIGHT*.md`, `REPORT_JOUR1.md`, `02_FORCING_STATIC_NOAHMP.md`.

---

## 5. Simulation Directory Renaming in `NoahMP_Morocco`

Following the functional renaming of `NoahMP_Morocco/experiments/NorthMor/` (see `NoahMP_Morocco/docs/NAMING_MAP.md`), all inputs in `configs/paths.yaml` and `scripts/` point to the descriptive simulation paths below, while validation reference archives and pre-extracted routing streamflow caches are stored locally inside `data/reference/` (git-ignored):

| Legacy path (`NoahMP_Morocco`, tag `smap-da-sims-v1`) | Current path | Role in `smap-da-limits` |
|---|---|---|
| `experiments/NorthMor/SPINUP/` | `NoahMP_Morocco/experiments/NorthMor/spinup_reference_2005_2015/` | 11-year open-loop reference spin-up (`2005–2015`) |
| `experiments/NorthMor/matrix_2016_2020/` | `NoahMP_Morocco/experiments/NorthMor/smap_assimilation_2016_2020/` | Production `OPL`, `DA_cdf`, `DA_nocdf` (`2016–2020`) and `sensitivity_2018/` ablation runs |
| `experiments/NorthMor/routing/cache_streamflow_2017/` | `smap-da-limits/data/reference/routing_streamflow_caches/2017/` | Frozen 2017 HyMAP-2 streamflow cache (`MANIFEST_sha256.tsv`) |
| `experiments/NorthMor/routing/cache_streamflow_2018/` | `smap-da-limits/data/reference/routing_streamflow_caches/2018/` | Frozen 2018 HyMAP-2 streamflow cache (`MANIFEST_sha256.tsv`) |
| `paper1/{tables,figures}/` | `smap-da-limits/data/reference/{tables,figures}/` | Frozen reference deliverables for `99_reproducibility_check.py` |
| `scripts/smap_da_limits/` *(runtime write side-effect of script 24)* | `smap-da-limits/results/scripts_internal/` | Internal script archive written strictly inside `results/` |
