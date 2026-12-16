#!/usr/bin/env python3
"""
Copy and sanitize 22 verified upstream CSV tables into manuscript/data/existing/.

Description:
    Copies 22 pre-existing validated CSV deliverables from results/ into
    manuscript/data/existing/ without altering retained values. Strips any rows
    belonging to gauged catchments or routed river basins (Lalla Chafia, Sidi
    Jabeur, Sebou amont, Sebou, Bouregreg) to enforce the study scope (no
    streamflow, no HyMAP, no gauged basins, no ABH data), logs every removal,
    and generates manuscript/data/existing/README.md with one summary line per
    table (content, units, source script, and filtering audit).
Inputs:
    22 CSV tables across results/{water_balance, interannual,
    increments_and_spread, et_and_vegetation}/.
Outputs:
    manuscript/data/existing/*.csv (22 tables) and manuscript/data/existing/README.md.
Usage:
    python scripts/47_prepare_existing_tables.py
Dependencies:
    pandas; internal module smap_da_limits.paths.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-16    Last modified: 2026-12-16
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO_ROOT = PATHS.repo_root
OUT_DIR = REPO_ROOT / "manuscript" / "data" / "existing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact specification of all 22 tables:
# (filename, results_subdir, source_script, content_desc, units, filter_rule)
TABLES_SPEC = [
    (
        "march2018_ryu_test.csv",
        "water_balance",
        "scripts/07_perturbation_bias_correction_test_march2018.py",
        "March 2018 domain water balance, ensemble spread, and member-20 departure for 7 perturbation/recentering runs",
        "mm, m3/m3",
        None,
    ),
    (
        "march2018_mechanism_budget.csv",
        "water_balance",
        "scripts/08_mechanism_budget_ensemble_march2018.py",
        "March 2018 domain step-by-step water-mass budget across perturbation, Ryu recentering, QC, midrange clamping, and recovery for 4 instrumented ensemble runs",
        "mm",
        None,
    ),
    (
        "march2018_mechanism_budget_da.csv",
        "water_balance",
        "scripts/09_mechanism_budget_assimilation_march2018.py",
        "March 2018 domain instrumented water-mass budget (perturbation, recentering, QC, midrange pert/DA, recovery, EnKF increments) for 4 ensemble + 2 DA runs",
        "mm",
        ("region", {"Lalla_Chafia", "Sidi_Jabeur"}),
    ),
    (
        "march2018_mechanism_budget_da_by_theta1.csv",
        "water_balance",
        "scripts/09_mechanism_budget_assimilation_march2018.py",
        "March 2018 domain instrumented water-mass budget stratified by surface soil moisture (theta1) class for ensemble and DA runs",
        "mm, cells",
        None,
    ),
    (
        "march2018_mechanism_by_theta1_class.csv",
        "water_balance",
        "scripts/08_mechanism_budget_ensemble_march2018.py",
        "March 2018 ensemble mechanism budget stratified by surface soil moisture (theta1) class",
        "mm, cells",
        None,
    ),
    (
        "march2018_mechanism_by_texture.csv",
        "water_balance",
        "scripts/08_mechanism_budget_ensemble_march2018.py",
        "March 2018 ensemble mechanism budget stratified by STAS soil texture class",
        "mm, cells",
        None,
    ),
    (
        "water_balance_corrected_2018_annual.csv",
        "water_balance",
        "scripts/05_water_balance_2018.py",
        "2018 annual and JJA domain water balance, 4-layer EnKF increments, and closure residuals for 6 sensitivity/production runs",
        "mm",
        None,
    ),
    (
        "water_balance_corrected_2018_monthly.csv",
        "water_balance",
        "scripts/05_water_balance_2018.py",
        "2018 monthly domain water balance, 4-layer EnKF increments, and closure residuals for 6 sensitivity/production runs",
        "mm",
        None,
    ),
    (
        "water_balance_2017_annual.csv",
        "water_balance",
        "scripts/06_water_balance_2017_comparison.py",
        "2017 annual and JJA domain water balance, 4-layer EnKF increments, and closure residuals (note: Residu_mm includes +Incr_EnKF)",
        "mm",
        None,
    ),
    (
        "water_balance_2018_vs_2017.csv",
        "water_balance",
        "scripts/06_water_balance_2017_comparison.py",
        "Direct domain comparison of 2017 (dry) vs 2018 (wet) annual fluxes, storage change, EnKF increments, and residuals across 4 runs",
        "mm",
        None,
    ),
    (
        "clean_differences_2017.csv",
        "water_balance",
        "scripts/06_water_balance_2017_comparison.py",
        "2017 annual and JJA pairwise domain water-balance differences (ensemble, observation, and wilting-filter effects)",
        "mm",
        None,
    ),
    (
        "clean_differences_2018.csv",
        "water_balance",
        "scripts/05_water_balance_2018.py",
        "2018 annual, JJA, and monthly pairwise domain water-balance differences across production and corrected systems",
        "mm",
        None,
    ),
    (
        "A6_annual_budget.csv",
        "interannual",
        "scripts/28_interannual_variability_2016_2020.py",
        "2016-2020 annual domain water budget (P, ET components, Qs, Qsb, 4-compartment storage deltas, residual, applied increment) for OPL, DA_nocdf, DA_cdf",
        "mm",
        ("region", {"Lalla Chafia", "Sidi Jabeur", "Sebou amont"}),
    ),
    (
        "A6_annual_contrasts.csv",
        "interannual",
        "scripts/28_interannual_variability_2016_2020.py",
        "2016-2020 annual domain water-budget contrasts (DA_nocdf - OPL and DA_cdf - OPL)",
        "mm",
        ("region", {"Lalla Chafia", "Sidi Jabeur", "Sebou amont"}),
    ),
    (
        "A6_et_vs_gleam.csv",
        "interannual",
        "scripts/28_interannual_variability_2016_2020.py",
        "2016-2020 annual domain ET bias vs GLEAM v4.3a for OPL, DA_nocdf, and DA_cdf",
        "mm, cells",
        ("region", {"Lalla Chafia", "Sidi Jabeur", "Sebou amont"}),
    ),
    (
        "A6b_et_vs_wapor.csv",
        "interannual",
        "scripts/29_interannual_increments_and_wapor_reconciliation.py",
        "2018-2020 annual soil evaporation (E), transpiration (T), and E+T evaluation vs FAO WaPOR v3 over harmonized 5,379-cell WaPOR mask",
        "mm, cells",
        None,
    ),
    (
        "A6b_increments_written_vs_applied.csv",
        "interannual",
        "scripts/29_interannual_increments_and_wapor_reconciliation.py",
        "2016-2020 annual domain positive/negative/net archived 4-layer EnKF increments vs water-budget-inferred applied increment (DA_nocdf, DA_cdf, DA_corr 2018)",
        "mm",
        ("region", {"Lalla Chafia", "Sidi Jabeur", "Sebou amont"}),
    ),
    (
        "A4c_setsoilm_logic.csv",
        "increments_and_spread",
        "scripts/25_written_vs_applied_increments_budget.py",
        "Code audit of noahmp401_setsoilm.F90 (pre-processor guards, bounds clamping, midrange fallback, and recentering logic)",
        "text / Fortran lines",
        None,
    ),
    (
        "A4c_increments_written_vs_applied.csv",
        "increments_and_spread",
        "scripts/25_written_vs_applied_increments_budget.py",
        "2018 monthly and annual domain written 4-layer EnKF increments vs budget-inferred applied increments for DA_corr vs ENS_corr",
        "mm",
        ("region", {"Lalla Chafia", "Sidi Jabeur", "Sebou amont"}),
    ),
    (
        "applied_vs_archived_increments_summary_v2.csv",
        "increments_and_spread",
        "scripts/16_highfreq_applied_vs_archived_increments.py",
        "High-frequency (15-min, Nov 2018) comparison of archived vs truly applied soil-moisture increments across layers 1-4 and full column",
        "mm, dimensionless r/ratio",
        None,
    ),
    (
        "et_evaluation_corrected_2018.csv",
        "et_and_vegetation",
        "scripts/11_et_evaluation_gleam_wapor_2018.py",
        "2018 annual and seasonal ET evaluation (bias, rel. bias, RMSD, ubRMSD, spatial r) vs GLEAM v4.3a and WaPOR v3 for Domain and 7 soil textures",
        "mm, %, dimensionless r",
        ("stratum", {"Sebou", "Bouregreg"}),
    ),
    (
        "et_direction_of_change_corrected_2018.csv",
        "et_and_vegetation",
        "scripts/11_et_evaluation_gleam_wapor_2018.py",
        "2018 pairwise ET direction-of-change vs GLEAM v4.3a and WaPOR v3 for Domain and 7 soil textures",
        "mm, %",
        ("stratum", {"Sebou", "Bouregreg"}),
    ),
]


def main() -> None:
    readme_lines = [
        "# Existing Validated Tables (`manuscript/data/existing/`)",
        "",
        "Copied from `results/` without altering retained values. All gauged-catchment and routed-basin rows (`Lalla Chafia`, `Sidi Jabeur`, `Sebou amont`, `Sebou`, `Bouregreg`) were stripped so this folder contains strictly domain-level and texture-level LSM/satellite diagnostics (zero ABH data, zero streamflow, zero HyMAP).",
        "",
        "| Table | Content | Units | Source Script | Removed Rows/Columns (Gauged Basins / Streamflow) |",
        "|---|---|---|---|---|",
    ]

    removals_summary = []

    for fname, subdir, src_script, desc, units, frule in TABLES_SPEC:
        src_path = PATHS.out_key(subdir) / fname
        if not src_path.exists():
            raise FileNotFoundError(f"Expected upstream CSV missing: {src_path}")
        dst_path = OUT_DIR / fname

        if frule is None:
            shutil.copy2(src_path, dst_path)
            df_chk = pd.read_csv(dst_path)
            note = f"None (byte-for-byte copy; {len(df_chk)} rows × {df_chk.shape[1]} cols)"
        else:
            col_name, bad_vals = frule
            df = pd.read_csv(src_path)
            n_before = len(df)
            removed_counts = {v: int((df[col_name] == v).sum()) for v in sorted(bad_vals) if (df[col_name] == v).any()}
            df_clean = df[~df[col_name].isin(bad_vals)].copy()
            df_clean.to_csv(dst_path, index=False)
            n_removed = n_before - len(df_clean)
            detail = ", ".join(f"`{k}` ({v})" for k, v in removed_counts.items())
            note = f"Removed {n_removed}/{n_before} rows where `{col_name}` in {{{detail}}}; kept {len(df_clean)} rows × {df_clean.shape[1]} cols"
            removals_summary.append((fname, n_removed, n_before, removed_counts, len(df_clean)))

        readme_lines.append(f"| `{fname}` | {desc} | {units} | `{src_script}` | {note} |")
        print(f"[OK] {fname:46s} -> {note}")

    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(f"\n[OK] Wrote {readme_path} ({len(TABLES_SPEC)} tables documented, {len(removals_summary)} filtered).")


if __name__ == "__main__":
    main()
