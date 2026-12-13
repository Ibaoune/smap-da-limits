#!/usr/bin/env python3
"""
Verify reproducibility of regenerated tables and figures against the reference archive.

Description:
    Compares every regenerated CSV table (numeric relative tolerance <= 1e-6)
    and PNG figure (underlying data and pixel-by-pixel comparison) inside
    results/ against the archived originals in NOAHMP_ROOT via an explicit
    old-to-new mapping table.
Inputs:
    inputs.reference_tables_dir, inputs.reference_figures_dir via
    configs/paths.yaml; regenerated deliverables inside results/.
Outputs:
    results/caches/reproducibility_check_summary.json and console summary.
Usage:
    python scripts/99_reproducibility_check.py
Dependencies:
    numpy, pandas, Pillow; internal module smap_da_limits.paths.
Provenance:
    Adapted from the NoahMP_Morocco simulation repository
    (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-12    Last modified: 2026-12-12
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REF_TABLES = PATHS.input_key("reference_tables_dir")
REF_FIGURES = PATHS.input_key("reference_figures_dir")
REL_TOL = 1e-6

# (new_rel_under_results, ref_base, ref_rel)
FIG_PAIRS = [
    ("main_figures/fig02_wilting_qc_rejection_fraction.png", "figures", "fig_02.png"),
    ("main_figures/fig03_wilting_qc_selection_bias.png", "figures", "fig_03.png"),
    ("main_figures/fig04_spring_drydown_smap_vs_model.png", "figures", "fig_04.png"),
    ("main_figures/fig05_monthly_da_minus_ol_changes.png", "figures", "fig_05.png"),
    ("main_figures/fig06_wilting_filter_ablation_2018.png", "figures", "fig_06.png"),
    ("main_figures/fig07_water_balance_and_perturbation_mechanisms.png", "figures", "fig_07.png"),
    ("main_figures/fig08_et_evaluation_gleam_and_wapor.png", "figures", "fig_08.png"),
    ("main_figures/fig09_streamflow_response_hymap2_2018.png", "figures", "fig_09.png"),
    ("main_figures/fig10_production_vs_corrected_system_2018.png", "figures", "fig_10.png"),
    ("supplementary_figures/figS01_bouregreg_baseflow_and_routing_invariance.png", "figures", "fig_Sa.png"),
    ("supplementary_figures/figS02_highfreq_applied_vs_archived_increments.png", "figures", "fig_Sb.png"),
    ("supplementary_figures/figS03_normalized_innovations_and_spread.png", "figures", "fig_Sc.png"),
    ("supplementary_figures/figS04_lalla_chafia_innovations_and_baseflow.png", "figures", "fig_Sd.png"),
    ("supplementary_figures/diag_lai_delta_monthly.png", "figures", "A1_delta_lai_monthly.png"),
    ("supplementary_figures/diag_et_partitioning_contrasts.png", "figures", "A1_et_partitioning_contrasts.png"),
    ("supplementary_figures/diag_lai_bias_map_2018.png", "figures", "A1_lai_bias_map_2018.png"),
    ("supplementary_figures/diag_wapor_direction_of_change.png", "figures", "A1_wapor_direction_of_change.png"),
    ("supplementary_figures/diag_lai_control_modis_vs_ens_corr_2018.png", "figures", "A1b_lai_control_modis_vs_ens_corr_2018.png"),
    ("supplementary_figures/diag_flow_partition_bars.png", "figures", "A2_flow_partition_bars.png"),
    ("supplementary_figures/diag_rainfall_events_scatter.png", "figures", "A2_rainfall_events_scatter.png"),
    ("supplementary_figures/diag_streamflow_hydrographs_2018.png", "figures", "A2_streamflow_hydrographs_2018.png"),
    ("supplementary_figures/diag_precip_forcing_2018_hydro_season.png", "figures", "A3_2018_hydro_season_forcing_comparison.png"),
    ("supplementary_figures/diag_precip_lag_correlation_summary.png", "figures", "A3_lag_correlation_summary.png"),
    ("supplementary_figures/diag_precip_metrics_by_basin_and_elevation.png", "figures", "A3_metrics_by_basin_and_elevation.png"),
    ("supplementary_figures/diag_precip_stations_map_elevation_basins.png", "figures", "A3_stations_map_elevation_basins.png"),
    ("supplementary_figures/diag_drydown_tau_distribution_by_texture.png", "figures", "A4_drydown_tau_distribution_by_texture.png"),
    ("supplementary_figures/diag_drydown_tau_seasonal_and_basins.png", "figures", "A4_drydown_tau_seasonal_and_basins.png"),
    ("supplementary_figures/diag_groundwater_dynamics_2018.png", "figures", "A4_groundwater_dynamics_2018.png"),
    ("supplementary_figures/diag_smap_retrievals_vs_soil_limits.png", "figures", "A4_smap_retrievals_vs_soil_limits.png"),
    ("supplementary_figures/diag_drydown_cache_vs_direct_comparison.png", "figures", "A4b_cache_vs_direct_comparison.png"),
    ("supplementary_figures/diag_drydown_robustness_curves.png", "figures", "A4b_drydown_robustness_curves.png"),
    ("supplementary_figures/diag_dynamic_range_distributions.png", "figures", "A4b_dynamic_range_distributions.png"),
    ("supplementary_figures/diag_groundwater_recharge_budget.png", "figures", "A4b_groundwater_recharge_budget.png"),
    ("supplementary_figures/diag_increments_written_vs_applied.png", "figures", "A4c_written_vs_applied.png"),
    ("supplementary_figures/diag_omf_jja_map.png", "figures", "A5_omf_jja_map.png"),
    ("supplementary_figures/diag_increment_gap_by_surface_soil_moisture.png", "figures", "A5b_gap_by_theta1.png"),
    ("supplementary_figures/diag_interannual_contrasts_2016_2020.png", "figures", "A6_annual_contrasts.png"),
    ("supplementary_figures/diag_interannual_streamflow_kge_2016_2020.png", "figures", "A6_kge_by_year.png"),
]

FIG_DATA_PAIRS = [
    ("main_figures/fig02_wilting_qc_rejection_fraction_data.csv", "figures", "fig_02_data.csv"),
    ("main_figures/fig03_wilting_qc_selection_bias_data.csv", "figures", "fig_03_data.csv"),
    ("main_figures/fig04_spring_drydown_smap_vs_model_data.csv", "figures", "fig_04_data.csv"),
    ("main_figures/fig05_monthly_da_minus_ol_changes_data.csv", "figures", "fig_05_data.csv"),
    ("main_figures/fig06_wilting_filter_ablation_2018_data.csv", "figures", "fig_06_data.csv"),
    ("main_figures/fig07_water_balance_and_perturbation_mechanisms_data.csv", "figures", "fig_07_data.csv"),
    ("main_figures/fig08_et_evaluation_gleam_and_wapor_data.csv", "figures", "fig_08_data.csv"),
    ("main_figures/fig09_streamflow_response_hymap2_2018_data.csv", "figures", "fig_09_data.csv"),
    ("main_figures/fig10_production_vs_corrected_system_2018_data.csv", "figures", "fig_10_data.csv"),
    ("supplementary_figures/figS01_bouregreg_baseflow_and_routing_invariance_data.csv", "figures", "fig_Sa_data.csv"),
    ("supplementary_figures/figS02_highfreq_applied_vs_archived_increments_data.csv", "figures", "fig_Sb_data.csv"),
    ("supplementary_figures/figS03_normalized_innovations_and_spread_data.csv", "figures", "fig_Sc_data.csv"),
    ("supplementary_figures/figS04_lalla_chafia_innovations_and_baseflow_data.csv", "figures", "fig_Sd_data.csv"),
]


def compare_csv(new_path: Path, ref_path: Path) -> dict:
    if not new_path.exists():
        return {"status": "MISSING_NEW", "max_rel_diff": None}
    if not ref_path.exists():
        return {"status": "MISSING_REF", "max_rel_diff": None}
    if new_path.read_bytes() == ref_path.read_bytes():
        return {"status": "EXACT_BYTES", "max_rel_diff": 0.0}
    try:
        df_new = pd.read_csv(new_path, comment="#")
        df_ref = pd.read_csv(ref_path, comment="#")
    except Exception as exc:
        return {"status": "PARSE_DIFF", "note": str(exc)[:120], "max_rel_diff": None}
    if list(df_new.columns) != list(df_ref.columns) or len(df_new) != len(df_ref):
        return {
            "status": "SHAPE_DIFF",
            "new_shape": list(df_new.shape),
            "ref_shape": list(df_ref.shape),
            "max_rel_diff": None,
        }
    max_rel = 0.0
    for col in df_ref.columns:
        s_ref = pd.to_numeric(df_ref[col], errors="coerce")
        s_new = pd.to_numeric(df_new[col], errors="coerce")
        mask = s_ref.notna() & s_new.notna()
        if mask.any():
            a = s_ref[mask].to_numpy(dtype=float)
            b = s_new[mask].to_numpy(dtype=float)
            denom = np.maximum(np.abs(a), 1e-12)
            rel = float(np.max(np.abs(b - a) / denom))
            if rel > max_rel:
                max_rel = rel
    status = "REPRODUCED" if max_rel <= REL_TOL else "DIFF"
    return {"status": status, "max_rel_diff": max_rel}


def compare_png(new_path: Path, ref_path: Path) -> dict:
    if not new_path.exists():
        return {"status": "MISSING_NEW", "pixel_diff_pct": None}
    if not ref_path.exists():
        return {"status": "MISSING_REF", "pixel_diff_pct": None}
    with Image.open(new_path) as im_n, Image.open(ref_path) as im_r:
        a = np.asarray(im_n.convert("RGBA"))
        b = np.asarray(im_r.convert("RGBA"))
    if a.shape != b.shape:
        return {"status": "SIZE_DIFF", "new_size": list(a.shape), "ref_size": list(b.shape)}
    diff_px = np.any(a != b, axis=-1)
    pct = float(100.0 * np.mean(diff_px))
    return {"status": "EXACT_PIXELS" if pct == 0.0 else "PIXEL_DIFF", "pixel_diff_pct": round(pct, 4)}


def main() -> None:
    report = {"figures": {}, "figure_data": {}, "tables": {}}

    for new_rel, _, ref_rel in FIG_PAIRS:
        report["figures"][new_rel] = compare_png(PATHS.out(new_rel), REF_FIGURES / ref_rel)

    for new_rel, _, ref_rel in FIG_DATA_PAIRS:
        report["figure_data"][new_rel] = compare_csv(PATHS.out(new_rel), REF_FIGURES / ref_rel)

    # Compare all regenerated CSVs across process subdirs against matching names in REF_TABLES
    for subdir in (
        "drydown_and_qc",
        "water_balance",
        "et_and_vegetation",
        "streamflow_and_catchments",
        "increments_and_spread",
        "precipitation_forcing",
        "interannual",
    ):
        d = PATHS.out_key(subdir)
        if not d.exists():
            continue
        for csv_p in sorted(d.glob("*.csv")):
            ref_p = REF_TABLES / csv_p.name
            if ref_p.exists():
                report["tables"][f"{subdir}/{csv_p.name}"] = compare_csv(csv_p, ref_p)

    out_json = PATHS.out_key("caches", mkdir=True) / "reproducibility_check_summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    for grp in ("figures", "figure_data", "tables"):
        counts: dict[str, int] = {}
        for v in report[grp].values():
            st = v["status"]
            counts[st] = counts.get(st, 0) + 1
        print(f"[{grp.upper()}] total={len(report[grp])} | {counts}")
    print(f"[OK] Saved reproducibility summary: {out_json}")


if __name__ == "__main__":
    main()
