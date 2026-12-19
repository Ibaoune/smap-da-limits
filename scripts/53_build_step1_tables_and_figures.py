#!/usr/bin/env python3
"""
Build Tables 3 & 4 verification CSV, step1 README, and 3 publication figures (Step 1 - Parts E & Deliverables).

Description:
    Consolidates verified outputs from scripts 49, 50, 51, and 52 to produce:
      1. manuscript/data/step1/tables_3_4_verification.csv
      2. manuscript/data/step1/README.md
      3. Three publication-quality figures (PNG 300 dpi + PDF, English labels) in
         manuscript/figures/step1/:
         - fig01_perturbation_pairing_and_ol_daic.{png,pdf}
         - fig02_state_perturbation_mechanisms_march2018.{png,pdf}
         - fig03_offline_gmao_forcing_chain_and_k1_bug.{png,pdf}
Inputs:
    manuscript/data/step1/*.csv; results/caches/step1_part{A,B,C,D}_audit.json.
Outputs:
    manuscript/data/step1/tables_3_4_verification.csv
    manuscript/data/step1/README.md
    manuscript/figures/step1/fig0{1,2,3}_*.{png,pdf}
Usage:
    python scripts/53_build_step1_tables_and_figures.py
Dependencies:
    numpy, pandas, matplotlib; Python standard library; internal module smap_da_limits.paths.
Author: M. El Aabaribaoune (@um6p)
Created: 2026-12-19    Last modified: 2026-12-19
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO = PATHS.repo_root
STEP1_DATA = REPO / "manuscript" / "data" / "step1"
STEP1_FIGS = REPO / "manuscript" / "figures" / "step1"
STEP1_FIGS.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def build_tables_3_4_verification(partA: dict, partB: dict, partC: dict, partD: dict) -> pd.DataFrame:
    """Create exhaustive verification matrix for V4 Tables 3 & 4 with explicit status and citations."""
    rows = [
        # --- V4 manuscript draft provenance note ---
        (
            "V4_draft_provenance", "ALL", "Exact V4 draft file text",
            "Draft V4 Tables 3 & 4 source text",
            "V4 manuscript draft file is not archived in smap-da-limits or NoahMP_Morocco; every technical attribute below is verified directly against lis.config, logs, binaries, restarts, and LISF 7.5 source code.",
            "non vérifiable",
            "Repository filesystem audit (find/grep across smap-da-limits and NoahMP_Morocco; consistent with manuscript/notes/checks.md:33)",
        ),
        # --- TABLE 3: Core 2016-2020, 2017, 2018 & Spin-up runs ---
        (
            "Table_3", "SPINUP_OPL", "Members, period, perturbations",
            "1 member, 2005-2015, unperturbed deterministic spin-up",
            "1 member, 2005-01-01 to 2016-01-01 (11 annual chunks), forcing/state/obs pert = none, provides OPL 2016-01-01 restart (sha256: 422f8d3e79).",
            "confirmé",
            "run_configurations.csv (SPINUP_OPL); spinup_reference_2005_2015/SPINUP_OPL/generated/configs/lis_spinup_2005.config:43,155-156",
        ),
        (
            "Table_3", "SPINUP_DA", "Members, period, perturbations, 2016-01-01 spread",
            "20-member EnKF warm-up providing 2016-01-01 DA restart",
            "20 members, 2015-04-01 to 2016-01-01 (9 monthly chunks; fed by 20-member ENS_OPL_2015), GMAO forcing (1hr) + state (3hr) + obs (6hr) pert active, pert_bias_corr=1 hardcoded; 2016-01-01 mean cell std: L1=0.0508, L2=0.0153, L3=0.0086, L4=0.0021 m3/m3, WA=3.67 mm, S_total=13.66 mm.",
            "confirmé",
            "run_configurations.csv (SPINUP_DA); initial_states_by_member.csv; step1_partB_audit.json (B5_spinup_da_spread)",
        ),
        (
            "Table_3", "OPL_2016_2020", "Members, binary, perturbations, monthly invariance",
            "1 member, unperturbed open-loop 2016-2020, src/lisf/lis/LIS",
            "1 member, 60 monthly configs with ZERO physics/perturbation changes across 60 months (only dates/paths/restarts vary), pert=none, n_da=0, binary src/lisf/lis/LIS (sha256: 713ee143...).",
            "confirmé",
            "run_configurations.csv (OPL_2016_2020); binaries_and_patches.csv",
        ),
        (
            "Table_3", "DA_nocdf_2016_2020", "Data assimilation filter algorithm",
            "Perturbed-observation EnKF (20 members)",
            "Perturbed-observation EnKF confirmed in all 60 lis.config ('EnKF', line 71), logs ('Assimilating Observations using EnKF for DA instance 1'), and source (enkf_Mod.F90:270,394 -> enkf_general.F90:187). NOT EnSRF.",
            "confirmé",
            "run_configurations.csv; src/lisf/lis/dataassim/algorithm/enkf/enkf_Mod.F90:270,394; enkf_general.F90:187",
        ),
        (
            "Table_3", "DA_nocdf_2016_2020", "Ryu recentering (pert_bias_corr)",
            "Config value vs effective behavior",
            "lis.config line 96 sets Apply perturbation bias correction: 0, but src/lisf/lis/core/LIS_readConfig.F90:793 hardcodes pert_bias_corr = 1 (lines 795-797 commented out). Recentering is ACTIVE (forcing with k=1 bug + state).",
            "corrigé",
            "lis_DA_SMAP_nocdf_noirr_2016-01.config:96; src/lisf/lis/core/LIS_readConfig.F90:793-797; LIS_metforcingMod.F90:1368,1458",
        ),
        (
            "Table_3", "DA_cdf_2016_2020", "Initial state, config diff, and perturbation pairing vs DA_nocdf",
            "Same initial state and perturbations as DA_nocdf; only CDF matching differs",
            "EXACT 100.0000% match on 2016-01-01 surf & pert restarts (same sha256), EXACT 100.0000% forcing/state/obs DAPERT across all 60 months, EXACT 0.000000 mm/d diff on daily TotalPrecip_tavg across all 1,827 days. Only 5 config lines differ (paths + scaling strategy='CDF matching' + NorthMor model/obs CDF files).",
            "confirmé",
            "config_differences.csv; initial_state_differences.csv; perturbation_pairing.csv; step1_partC_audit.json",
        ),
        (
            "Table_3", "OL_DAIC_2017 & OL_DAIC_2018", "Binary equivalence (lis/make/LIS vs lis/LIS)",
            "Uses src/lisf/lis/make/LIS; identical to production src/lisf/lis/LIS?",
            "IDENTICAL byte-for-byte: sha256 713ee1434d298e39b4d993eb1566601d8481e2a7fd4edfd7f256e906dddc0e3a (16,666,992 bytes, 2026-10-24T21:48:26Z).",
            "confirmé",
            "binaries_and_patches.csv (src/lisf)",
        ),
        (
            "Table_3", "OL_DAIC_2017 & OL_DAIC_2018", "Construction of initial restart file",
            "Ensemble mean of DA_nocdf on Jan 1 (commonly assumed)",
            "NOT the ensemble mean nor a single fixed member: copied from OPL restart template and filled per cell with the exact 47-variable state of the DA_nocdf member whose 2 m soil-column water is closest to the 20-member mean (per-cell soil medoid; 16,030/16,030 cells & 47/47 vars exact). Leaves WA unconstrained: 2018 mean -0.488 mm, max local 122.40 mm (7,150/1,597/87 cells >1/10/50 mm); 2017 mean -1.259 mm, max 134.59 mm (8,954/1,863/123 cells).",
            "corrigé",
            "initial_state_differences.csv; step1_partB_audit.json (B4_ol_daic_forensics)",
        ),
        (
            "Table_3", "ENS_OPL_2017 & DA_nocdf_nowilt_2017", "Jan 1 initial state & perturbation pairing vs DA_nocdf",
            "Same Jan 1 initial state and identical perturbations all year",
            "Initial state: identical 2017-01-01 surf & pert files configured (max_diff=0.000000; note original Jan 1 lislog overwritten by Oct 31 resume job -> direct Jan 1 log line non vérifiable, indirectly confirmed by 100.00% Jan 31 DAPERT match). Perturbation pairing: PARTIEL — 100.0000% in Jan, 99.4386% in Feb-Dec (rseed 100.00%, ntrmdt diverges on exactly 90 coastal cells whose water-cell predecessor in random_fields.F90:488-510 resets on DA_nocdf monthly restarts; domain precip diff -0.0009 mm/yr, local max 7.07 mm/d).",
            "corrigé",
            "perturbation_pairing.csv; step1_partB_audit.json; step1_partC_audit.json; src/lisf/lis/dataassim/perturb/gmaopert/random_fields.F90:488-510",
        ),
        (
            "Table_3", "ENS_OPL_2018 & DA_nocdf_nowilt_2018", "Jan 1 initial state & perturbation pairing vs DA_nocdf",
            "Same Jan 1 initial state and identical perturbations all year",
            "Initial state: EXACT identical 2018-01-01 surf & pert restarts verified directly in Jan lislogs (same sha256, max_diff=0.000000). Perturbation pairing vs DA_nocdf: PARTIEL — 100.00% Jan, 99.4386% Feb-May (90 coastal cells), then SAME SEQUENCE LAGGED BY 1 DRAW (1h forcing, 3h state) in Jun-Dec because *_restart_jun.config starts at 2018-06-01 00:00 while reading 201805312345 DAPERT (before realignment: 49.96% rseed, 0.00% ntrmdt, r=0.985 forc / 0.975 state; after +1 draw realignment: 100.00% rseed, 99.4386% ntrmdt, 100.00% & r=1.000000 on 15,940 non-coastal cells). C3 precip: Jan-May max 4.60 mm/d (90 cells, -0.0002 mm); Jun-Dec max 3.87 mm/d (16,030 cells, 214/214 d, +0.0007 mm). ENS_OPL_2018 vs DA_nocdf_nowilt_2018: EXACT 100.0000% all year (0.000000 mm/d diff).",
            "corrigé",
            "config_differences.csv; perturbation_pairing.csv; perturbation_lag_2018_audit.csv; step1_complement_audit.json; lis_ENS_OPL_2018_restart_jun.config:29,173",
        ),
        (
            "Table_3", "ENS_corr_2018 & DA_corr_2018", "Config, binary, and perturbation pairing",
            "State pert disabled, pert_bias_corr=0, wilting QC disabled (DA_corr), binary lisf_corr",
            "Config & binary confirmed (src/lisf_corr/lis/LIS, sha256 3bd7ba6d..., modifies LIS_readConfig.F90 + noahmp401_qc_soilmobs.F90). Pairing ENS_corr vs DA_corr: EXACT 100.0000% forcing DAPERT (all 13 dates) & 0.000000 mm/d daily precip diff (all 365 days). vs DA_nocdf: raw forcing DAPERT PARTIEL 99.4386% Feb-Dec (90 coastal cells), and applied precipitation differs on 365/365 days (-1.6858 mm/yr, max 9.65 mm/d) because pert_bias_corr=0 vs 1 (k=1 bug). Caveat: original Jan 1 lislog overwritten by failed post-completion resume job; in DA_corr_2018, reading 112-record DA_nocdf DAPERT with State pert='none' reads obspert from DA_nocdf's state block on Jan 1 (gmaopert_Mod.F90:2150-2255).",
            "corrigé",
            "run_configurations.csv; binaries_and_patches.csv; perturbation_pairing.csv; step1_partC_audit.json; gmaopert_Mod.F90:2150-2255",
        ),
        # --- TABLE 4: March 2018 ablation & diag_mech runs ---
        (
            "Table_4", "ENS_NOSTATE_201803", "Forcing pert, state pert, Ryu recentering, initial state",
            "Table 4 (inferred from outputs): forcing-only pert without state pert",
            "Forcing pert: GMAO active (SW std=0.30, Rain std=0.50). State pert: ABSENT ('none', line 168 -> applyLSMPert/qcsoilm/setsoilm NEVER called). Ryu recentering: ACTIVE on forcing (pert_bias_corr=1 hardcoded in src/lisf/lis/make/LIS despite config=0 at line 96!), INACTIVE on state. Initial state: ENS_OPL_2018 2018-02-28 23:45 (surf & pert).",
            "corrigé",
            "run_configurations.csv (ENS_NOSTATE_201803); lis_ENS_NOSTATE_201803.config:96,105,167-173; LIS_readConfig.F90:793",
        ),
        (
            "Table_4", "ENS_FORC_201803 & diag_mech/ENS_FORC_201803", "Forcing pert, state pert, Ryu recentering, initial state",
            "Table 4 (inferred from outputs): forcing-only perturbation, no state perturbation",
            "CRITICAL CORRECTION: State perturbation algorithm is 'GMAO scheme' (NOT 'none'!) with zero amplitude (std=0.00 on L1-L4 in custom noahmp_sm_pertattribs.txt). Consequently, applyLSMPert, noahmp401_qcsoilm, and noahmp401_setsoilm ARE STILL CALLED every 3h on pre-existing ensemble spread, triggering Ryu state recentering (+1.094 mm), midrange reset (+1.079 mm), and fallback recentering (-0.540 mm) in March 2018! Forcing pert: GMAO active (0.30/0.50). Ryu recentering: ACTIVE (hardcoded=1 in lisf/make/LIS; config=1 in diag_mech/lisf_diag). Initial state: ENS_OPL_2018 2018-02-28 23:45.",
            "corrigé",
            "run_configurations.csv; ENS_FORC_201803/config/lis_ENS_FORC_201803.config:167-181; ENS_FORC_201803/pert_package/noahmp_sm_pertattribs.txt; applied_vs_generated_perturbations.csv",
        ),
        (
            "Table_4", "ENS_FORC_201803_noRyu & diag_mech/ENS_FORC_201803_noRyu", "Forcing pert, state pert, Ryu recentering, initial state",
            "Table 4 (inferred from outputs): forcing-only pert, no Ryu recentering",
            "CRITICAL CORRECTION: State perturbation algorithm is ALSO 'GMAO scheme' with std=0.00 (NOT 'none'!), so noahmp401_setsoilm STILL runs every 3h and triggers midrange resets (-1.281 mm in March 2018) even with Ryu recentering DISABLED (pert_bias_corr=0 via lisf_ryu/lisf_diag). Forcing pert: GMAO active (0.30/0.50). Initial state: ENS_OPL_2018 2018-02-28 23:45.",
            "corrigé",
            "run_configurations.csv; ENS_FORC_201803_noRyu/config/lis_ENS_FORC_201803_noRyu.config:96,167-181; applied_vs_generated_perturbations.csv",
        ),
        (
            "Table_4", "ENS_STATE_201803 & diag_mech/ENS_STATE_201803", "Forcing pert, state pert, Ryu recentering, initial state",
            "Table 4 (inferred from outputs): state-only pert, no forcing pert",
            "PRECISION/CORRECTION: Forcing perturbation algorithm is 'GMAO scheme' with std=0.00 (NOT 'none'!) in custom forcing_pertattribs.txt (lognormal mult with std=0 gives factor=1.000, so forcing is numerically unperturbed while forcing RNG still advances). State pert: GMAO active (L1 std=0.004, L2-L4 std=0.00). Ryu recentering: ACTIVE (hardcoded=1 in lisf/make/LIS; config=1 in diag_mech/lisf_diag). March 2018 state ops: w_pert=+0.053, w_ryu=-9.177, w_qc=+0.049, w_mid=+18.595, w_rec=-1.585 mm. Initial state: ENS_OPL_2018 2018-02-28 23:45.",
            "corrigé",
            "run_configurations.csv; ENS_STATE_201803/pert_package/forcing_pertattribs.txt; applied_vs_generated_perturbations.csv",
        ),
        (
            "Table_4", "ENS_STATE_201803_noRyu & diag_mech/ENS_STATE_201803_noRyu", "Forcing pert, state pert, Ryu recentering, initial state",
            "Table 4 (inferred from outputs): state-only pert, no Ryu recentering",
            "PRECISION/CORRECTION: Forcing pert = 'GMAO scheme' with std=0.00 (NOT 'none'); State pert = GMAO (L1 std=0.004, L2-L4 std=0.00); Ryu recentering = DISABLED (pert_bias_corr=0 via lisf_ryu/lisf_diag). March 2018 state ops: w_pert=+0.001, w_ryu=0.000, w_qc=0.000, w_mid=+22.722, w_rec=0.000 mm. Initial state: ENS_OPL_2018 2018-02-28 23:45.",
            "corrigé",
            "run_configurations.csv; ENS_STATE_201803_noRyu/config/lis_ENS_STATE_201803_noRyu.config; applied_vs_generated_perturbations.csv",
        ),
        (
            "Table_4", "DA_nocdf_201803_diag & DA_cdf_201803_diag", "Filter, binary, instrumentation, initial state",
            "Instrumented March 2018 DA-NoCDF and DA-CDF runs",
            "Filter: EnKF (enkf_Mod.F90:270, NOT EnSRF; ensrf_Mod.F90 hunk in lisf_mech_diag.patch is dead code, while LIS_lsmMod.F90:1418-1425 instruments EnKF updates via LIS_lsm_DASetStateVar). Binary: src/lisf_diag/lis/LIS (sha256 bb16ab07...). Pert_bias_corr=1, forcing+state+obs pert active. Initial state: respective production 2018-03-01 00:00 surf & pert restarts.",
            "confirmé",
            "run_configurations.csv; binaries_and_patches.csv; patches/lisf_mech_diag.patch:84-94,308-329; DA_nocdf_201803_diag/logs/lislog.0000",
        ),
        (
            "Table_4", "DA_corr_201803_diag", "Filter, binary, perturbations, initial state",
            "Instrumented March 2018 DA_corr run",
            "Filter: EnKF (enkf_Mod.F90). Binary: src/lisf_diag_corr/lis/LIS (sha256 f019b730..., lisf_diag + nowilt patch). Forcing+obs pert active, State pert='none' (0 PERT/SETP records; only QCSM/SETD at DA steps: w_mid_da=+22.401 mm, w_enkf_incr=-44.683 mm). Pert_bias_corr=0, wilting QC disabled. Initial state: DA_corr_2018 2018-02-28 23:45.",
            "confirmé",
            "run_configurations.csv; binaries_and_patches.csv; applied_vs_generated_perturbations.csv",
        ),
        (
            "Table_4", "diag_mech logs (member granularity)", "Per-member state perturbation log availability",
            "Per-member vs ensemble-aggregated mech_diag logs",
            "LIS_mech_diagMod.F90 writes group means (nxx=10 for f=1,2 in PERT) and 20-member ensemble means (QCSM/SETM/SETP/SETD); individual-member (m=1..20) state adjustments are NOT logged (non vérifiable from mech_diag logs alone).",
            "non vérifiable",
            "patches/lisf_mech_diag.patch (LIS_mech_diagMod.F90:167-288)",
        ),
    ]

    df = pd.DataFrame(rows, columns=[
        "table_v4", "run_id", "attribute", "v4_claim_or_context",
        "verified_finding", "status", "source_citation",
    ])
    return df


def make_fig01_pairing_and_oldaic(partB: dict, partC: dict) -> None:
    """Fig 1 (2 panels): (a) Perturbation pairing timeline across pairs; (b) OL_DAIC_2018 medoid audit."""
    df_p = pd.read_csv(STEP1_DATA / "perturbation_pairing.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): % exact forcing (ntrmdt+rseed) pairing across monthly DAPERT timestamps (1..13)
    plot_specs = [
        ("DA_cdf_vs_DA_nocdf_2016_2020", "DA_cdf vs DA_nocdf (2016–2020, 60 mo)", "#1b9e77", "-", "o", 2.2),
        ("ENS_corr_2018_vs_DA_corr_2018", "ENS_corr vs DA_corr (2018)", "#7570b3", "--", "s", 2.0),
        ("ENS_OPL_2017_vs_DA_nocdf", "ENS_OPL / nowilt (2017) & *_corr (2018) vs DA_nocdf", "#d95f02", "-", "^", 2.0),
        ("ENS_OPL_2018_vs_DA_nocdf", "ENS_OPL / nowilt (2018) vs DA_nocdf", "#e7298a", "-", "D", 2.2),
    ]
    for pid, lbl, col, ls, mk, lw in plot_specs:
        sub = df_p[df_p["pair"] == pid].copy()
        if pid == "DA_cdf_vs_DA_nocdf_2016_2020":
            # Map first 13 months to x=1..13 (all 60 are 100.00%)
            x = np.arange(1, 14)
            y = np.full(13, 100.0)
        else:
            x = np.arange(1, len(sub) + 1)
            y = sub["forc_both_pct_exact"].to_numpy()
        ax1.plot(x, y, label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, alpha=0.92)

    ax1.set_xticks(np.arange(1, 14))
    ax1.set_xticklabels(["Jan\n23:45", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec\n23:45", "Jan+1\n00:00"], fontsize=7.5)
    ax1.set_ylim(-5, 107)
    ax1.set_ylabel("Identical (cell × member) pairs [%]")
    ax1.set_title("(a) Forcing DAPERT (ntrmdt + rseed) exact pairing")
    ax1.grid(True, alpha=0.25, linestyle=":")
    ax1.annotate(
        "99.44% (Feb–Dec):\n90 coastal cells affected by\nwater-cell rseed reset\non DA monthly restarts",
        xy=(3, 99.44), xytext=(3.6, 63),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
        fontsize=7.8, color="#8c3b00",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff6ee", ec="#d95f02", alpha=0.9),
    )
    ax1.annotate(
        "Jun–Dec 2018: same sequence\nlagged by 1 draw (0% raw;\nr=0.985 forc / 0.975 state;\n99.44% & r=1.000 after +1 draw)",
        xy=(6, 0.0), xytext=(6.4, 42),
        arrowprops=dict(arrowstyle="->", color="#e7298a", lw=1.0),
        fontsize=7.5, color="#8f1252",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff0f6", ec="#e7298a", alpha=0.92),
    )
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.25), frameon=True, framealpha=0.95, fontsize=7.2)

    # Panel (b): OL_DAIC_2018 member selection counts (proving per-cell soil medoid + m10/m20 peaks)
    ol18 = partB["B4_ol_daic_forensics"]["OL_DAIC_2018"]
    counts = np.array(ol18["medoid_forensic_proof"]["member_selection_counts_m1_to_m20"])
    members = np.arange(1, 21)
    colors = ["#d95f02" if m in (10, 20) else "#386cb0" for m in members]
    ax2.bar(members, counts, color=colors, edgecolor="black", linewidth=0.5, alpha=0.88)
    ax2.axhline(16030 / 20.0, color="gray", linestyle="--", linewidth=1.0, label="Uniform (801.5 cells/member)")
    ax2.set_xticks(members)
    ax2.set_xticklabels([str(m) for m in members], fontsize=7.5)
    ax2.set_ylim(0, 2750)
    ax2.set_xlabel("Selected DA_nocdf ensemble member (1–20)")
    ax2.set_ylabel("Number of grid cells selected")
    ax2.set_title("(b) OL_DAIC_2018 restart provenance: per-cell 2 m soil medoid")
    ax2.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax2.annotate(
        "Ref. members m10 & m20\n(Ryu anchors) over-selected\n(2,153 & 1,590 cells)",
        xy=(10, counts[9]), xytext=(1.2, 1650),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
        fontsize=7.7, color="#8c3b00",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff6ee", ec="#d95f02", alpha=0.92),
    )
    txt = (
        "Exact match: 16,030/16,030 cells (47/47 vars)\n"
        f"Mean ΔS = {ol18['mean_d_total_mm']:+.3f} mm (WA: {ol18['mean_d_wa_mm']:+.3f} mm)\n"
        f"Max |ΔS| = {ol18['max_abs_d_total_mm']:.2f} mm (WA: {ol18['max_abs_d_wa_mm']:.2f} mm)\n"
        f"Cells > 1 / 10 / 50 mm: {ol18['n_cells_gt_1mm']:,} / {ol18['n_cells_gt_10mm']:,} / {ol18['n_cells_gt_50mm']:,}"
    )
    ax2.text(
        0.98, 0.98, txt, transform=ax2.transAxes, ha="right", va="top",
        fontsize=7.5, bbox=dict(boxstyle="round,pad=0.32", fc="#f7f9fc", ec="#386cb0", alpha=0.94),
    )
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(STEP1_FIGS / f"fig01_perturbation_pairing_and_ol_daic.{ext}")
    plt.close(fig)


def make_fig02_state_mechanisms(partD: dict) -> None:
    """Fig 2 (2 panels): March 2018 mech_diag water-mass terms across runs and by theta1/texture."""
    df = pd.read_csv(STEP1_DATA / "applied_vs_generated_perturbations.csv")
    d2 = df[df["section"] == "D2_state_mech_diag"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Panel (a): Monthly water-mass change (mm) by operation across the 7 March 2018 diag_mech runs
    run_order = [
        ("ENS_FORC_201803_noRyu", "ENS_FORC\nnoRyu"),
        ("ENS_FORC_201803", "ENS_FORC\n(std=0!)"),
        ("ENS_STATE_201803_noRyu", "ENS_STATE\nnoRyu"),
        ("ENS_STATE_201803", "ENS_STATE"),
        ("DA_corr_201803_diag", "DA_corr\ndiag"),
        ("DA_cdf_201803_diag", "DA_cdf\ndiag"),
        ("DA_nocdf_201803_diag", "DA_nocdf\ndiag"),
    ]
    ops_plot = [
        ("w_ryu_state", "Ryu recentering (LIS_lsmMod)", "#377eb8"),
        ("w_midrange_pert", "Midrange reset (pert step)", "#e41a1c"),
        ("w_recenter_setp", "Fallback recenter (setsoilm)", "#984ea3"),
        ("w_midrange_da", "Midrange reset (DA step)", "#ff7f00"),
        ("w_enkf_incr_applied", "EnKF applied increment", "#4daf4a"),
    ]
    x = np.arange(len(run_order))
    width = 0.16
    for idx_op, (op_key, op_lbl, col) in enumerate(ops_plot):
        vals = []
        for rid, _ in run_order:
            s = d2[(d2["run_id"] == rid) & (d2["operation"] == op_key) & (d2["stratum_type"] == "layer") & (d2["stratum"] == "Total")]
            vals.append(float(s["monthly_sum_mm"].iloc[0]) if len(s) else 0.0)
        ax1.bar(x + (idx_op - 2) * width, vals, width=width, label=op_lbl, color=col, edgecolor="black", linewidth=0.4)

    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in run_order], fontsize=7.8)
    ax1.set_ylabel("Domain-mean water mass change [mm / month]")
    ax1.set_title("(a) March 2018 internal state operations (mech_diag)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): Stratification of w_midrange_pert and w_ryu_state by soil texture (7 NorthMor textures)
    tex_order = ["Sand", "Sandy Loam", "Silt Loam", "Loam", "Sandy Clay Loam", "Clay Loam", "Clay"]
    tex_short = ["Sand", "Sandy\nLoam", "Silt\nLoam", "Loam", "Sandy\nClay Loam", "Clay\nLoam", "Clay"]
    xc = np.arange(len(tex_order))
    w2 = 0.20
    series_b = [
        ("ENS_STATE_201803", "w_midrange_pert", "ENS_STATE: Midrange reset", "#e41a1c"),
        ("ENS_STATE_201803", "w_ryu_state", "ENS_STATE: Ryu recentering", "#377eb8"),
        ("DA_nocdf_201803_diag", "w_midrange_pert", "DA_nocdf: Midrange reset (pert)", "#fb9a99"),
        ("DA_nocdf_201803_diag", "w_ryu_state", "DA_nocdf: Ryu recentering", "#a6cee3"),
    ]
    n_cells_tex = []
    for tx in tex_order:
        s0 = d2[(d2["run_id"] == "ENS_STATE_201803") & (d2["stratum_type"] == "texture") & (d2["stratum"] == tx)]
        n_cells_tex.append(int(s0["n_cells"].iloc[0]) if len(s0) else 0)

    for idx_s, (rid, opk, lbl, col) in enumerate(series_b):
        vals = []
        for tx in tex_order:
            s = d2[(d2["run_id"] == rid) & (d2["operation"] == opk) & (d2["stratum_type"] == "texture") & (d2["stratum"] == tx)]
            vals.append(float(s["monthly_sum_mm"].iloc[0]) if len(s) else 0.0)
        ax2.bar(xc + (idx_s - 1.5) * w2, vals, width=w2, label=lbl, color=col, edgecolor="black", linewidth=0.4)

    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([f"{tl}\n({nc:,})" for tl, nc in zip(tex_short, n_cells_tex)], fontsize=7.4)
    ax2.set_xlabel("Soil texture class (cell count)")
    ax2.set_ylabel("Texture-mean water mass change [mm / month]")
    ax2.set_title("(b) Texture dependence: lower-bound (Sand) vs upper-bound (Clay) resets")
    ax2.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(STEP1_FIGS / f"fig02_state_perturbation_mechanisms_march2018.{ext}")
    plt.close(fig)


def make_fig03_offline_replay_k1_bug(partD: dict, comp: dict) -> None:
    """Fig 3 (2 panels): Offline GMAO forcing chain per member, 1/4 vs 4/4 frequency validation, & k=1 bug (March 2018)."""
    df = pd.read_csv(STEP1_DATA / "applied_vs_generated_perturbations.csv")
    d4_mar = df[(df["month"] == "2018-03") & (df["stratum_type"] == "member")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    members = np.arange(1, 21)
    prod = d4_mar[d4_mar["section"] == "D4_forcing_prod_buggy_k1"].sort_values("stratum")
    fixd = d4_mar[d4_mar["section"] == "D4_forcing_fixed_kf"].sort_values("stratum")

    # Panel (a): Generated vs Applied effective rainfall multiplier per member (March 2018, 35 cells)
    ax1.plot(members, prod["mean_3h_mm"].to_numpy(), "o--", color="#666666", lw=1.4, ms=4, label="Generated multiplier (GMAO raw)")
    ax1.plot(members, prod["std_3h_mm"].to_numpy(), "s-", color="#e41a1c", lw=2.0, ms=4.8, label="Applied — Production (Ryu, buggy k=1)")
    ax1.plot(members, fixd["std_3h_mm"].to_numpy(), "^-", color="#377eb8", lw=1.8, ms=4.5, label="Applied — Fixed (Ryu, k=f)")
    ax1.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax1.axvline(10.5, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.axvspan(10.5, 20.5, color="#fee5d9", alpha=0.22)
    ax1.text(5.5, 1.158, "Group 1 (m=1–10)\nRef: m10 (PERTURBED!)", ha="center", va="top", fontsize=7.8, color="#333333")
    ax1.text(15.5, 1.158, "Group 2 (m=11–20)\nRef: m20 (unperturbed)\nBuggy k=1 inverts m10!", ha="center", va="top", fontsize=7.8, color="#99000d")
    ax1.set_xticks(members)
    ax1.set_xticklabels([str(m) for m in members], fontsize=7.5)
    ax1.set_xlabel("Ensemble member index")
    ax1.set_ylabel("Mean rainfall multiplier (at :00 perturbed hours)")
    ax1.set_ylim(0.845, 1.175)
    ax1.set_title("(a) Generated vs applied rainfall multiplier (March 2018, 35 cells)")
    ax1.grid(True, alpha=0.25, linestyle=":")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.4)

    # Panel (b): Exact 5x5-IDW monthly rainfall bias — Group 1-10, Group 11-20, All 1-20 (1/4 steps) & All 1-20 (4/4 steps)
    c_mar = comp["part2_forcing_frequency_and_spread"]["months"]["2018-03"]
    v14 = c_mar["variants"]["one_in_four"]
    v44 = c_mar["variants"]["all_steps"]
    k1_u = c_mar["k1_bug_uncertainty"]["one_in_four"]

    # Exact group decomposition for 1/4 steps (fixed_kf group 11-20 = 0.0000; group 1-10 = 2 * fixed_all; prod 11-20 = 2*prod_all - g1)
    p14_all = v14["prod_buggy_k1"]["sim_bias_vs_imerg_mm"]
    f14_all = v14["fixed_kf"]["sim_bias_vs_imerg_mm"]
    n14_all = v14["no_ryu"]["sim_bias_vs_imerg_mm"]
    g1_14 = 2.0 * f14_all
    g2_prod_14 = 2.0 * p14_all - g1_14
    # Scale no_ryu group split proportionally from exact member replay
    d4m = partD["D4_forcing_chain_and_k1_bug"]["2018-03"]
    n14_g1 = d4m["groups_no_ryu"]["group_1_10"]["bias_full_mm"] * (n14_all / d4m["groups_no_ryu"]["all_1_20"]["bias_full_mm"])
    n14_g2 = 2.0 * n14_all - n14_g1

    p44_all = v44["prod_buggy_k1"]["sim_bias_vs_imerg_mm"]
    f44_all = v44["fixed_kf"]["sim_bias_vs_imerg_mm"]
    n44_all = v44["no_ryu"]["sim_bias_vs_imerg_mm"]

    glbls = ["Group 1–10\n(1/4 steps)", "Group 11–20\n(1/4 steps)", "All 1–20\n(1/4: actual LIS)", "All 1–20\n(4/4: hypothet.)"]
    xg = np.arange(4)
    w = 0.25
    v_prod = [g1_14, g2_prod_14, p14_all, p44_all]
    v_fixd = [g1_14, 0.0,        f14_all, f44_all]
    v_nory = [n14_g1, n14_g2,    n14_all, n44_all]

    b1 = ax2.bar(xg - w, v_prod, width=w, color="#e41a1c", edgecolor="black", lw=0.5, label="Production (Ryu, buggy k=1)")
    b2 = ax2.bar(xg,     v_fixd, width=w, color="#377eb8", edgecolor="black", lw=0.5, label="Fixed (Ryu, k=f)")
    b3 = ax2.bar(xg + w, v_nory, width=w, color="#4daf4a", edgecolor="black", lw=0.5, label="No-Ryu (pert_bias_corr=0)")

    # Overlay archived LIS ensemble-mean deltas at x=2 (exact match!) and x=3 (shows 4x mismatch!)
    lis_da_delta = c_mar["imerg_conserv_vs_opl"]["da_minus_opl_mm"]
    lis_ec_delta = c_mar["imerg_conserv_vs_opl"]["ens_corr_minus_opl_mm"]
    ax2.scatter([2 - w], [lis_da_delta], marker="*", s=115, color="gold", edgecolor="black", zorder=6, label=f"LIS DA−OPL ({lis_da_delta:+.2f} mm)")
    ax2.scatter([2 + w], [lis_ec_delta], marker="P", s=65, color="black", edgecolor="white", zorder=6, label=f"LIS ENS_corr−OPL ({lis_ec_delta:+.2f} mm)")

    ax2.axvline(2.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.09 if h >= 0 else -0.09
            ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=6.9)

    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(glbls, fontsize=7.6)
    ax2.set_ylim(-3.75, 4.15)
    ax2.set_ylabel("Monthly rainfall bias vs OPL / IMERG [mm]")
    ax2.set_title("(b) 1/4 vs 4/4 forcing frequency & k=1 bug (March 2018, 35 cells)")
    ax2.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax2.text(
        0.02, 0.97,
        (
            f"k=1 bug (1/4 steps, 35 cells):\n"
            f"{k1_u['mean_mm']:+.3f} ± {k1_u['se_mm']:.3f} mm ({k1_u['pct_of_opl_rain']:+.2f} ± {k1_u['se_pct']:.2f}%)\n"
            f"1/4 vs LIS anom: RMSE=0.00000, r=1.000\n"
            f"4/4 vs LIS anom: slope=3.89 (4× bias)"
        ),
        transform=ax2.transAxes, ha="left", va="top",
        fontsize=7.1, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e6", ec="#e41a1c", alpha=0.95),
    )
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8, ncol=1)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(STEP1_FIGS / f"fig03_offline_gmao_forcing_chain_and_k1_bug.{ext}")
    plt.close(fig)


def write_readme() -> None:
    content = """# Step 1 Audit Datasets — Configurations, Initial States & Perturbations (`manuscript/data/step1/`)

**Author:** M. El Aabaribaoune (@um6p)  
**Generated by:** `scripts/49_audit_run_configurations.py`, `scripts/50_audit_initial_states.py`, `scripts/51_audit_perturbation_sequences.py`, `scripts/52_audit_applied_perturbations.py`, `scripts/53_build_step1_tables_and_figures.py`  
**Source simulations (read-only):** `NoahMP_Morocco` (tag `smap-da-sims-v1`, `src/lisf` commit `f08dd59ae235dd6830a95ef7e0818d24386159c0`)  
**Data privacy:** Zero ABH hydrometric or rain-gauge data are used or included in any table.

---

## Inventory of CSV Tables

### 1. `run_configurations.csv` (Part A1, A3, A6)
Run × parameter matrix across all 26 audited LIS simulations (spin-ups, 2016–2020 production, 2017 & 2018 sensitivity, March 2018 ablation & `diag_mech` runs), including month-to-month invariance checks across all 60 monthly configs.
- `run_id`, `group`: Functional experiment identifier and study group (`spinup`, `2016-2020`, `2017`, `2018`, `2018-03`, `2018-03-diag`).
- `n_configs`, `first_config`: Count of `lis.config` files parsed and path (relative to `NOAHMP_ROOT`) of the initial config.
- `start_date`, `end_date`, `timestep`: Simulation start/end timestamps (`YYYY-MM-DD HH:MM`) and LSM timestep (`15mn`).
- `n_ensembles`, `n_met_forcings`, `met_forcings`: Ensemble size (`1` or `20`), number (`2`), and names (`MERRA2`, `GPM IMERG`) of meteorological forcings.
- `n_da_instances`, `da_algorithm_config`, `da_algorithm_log`, `da_scaling_strategy`: DA toggle (`0`/`1`), configured algorithm (`EnKF`), log-confirmed algorithm (`enkf_Mod.F90:270`), and scaling strategy (`none` vs `CDF matching`).
- `opt_run`, `dveg`, `opt_rsf`: Noah-MP physics options (`1`=SIMGM, `2`=dynamic phenology, `1`=Sakaguchi-Zeng).
- `forc_pert_alg`, `forc_pert_freq`, `forc_sw_std`, `forc_rain_std`: Forcing perturbation algorithm, frequency (`1hr`), and multiplicative std for SWdown (`0.30` or `0.00`) and rainfall (`0.50` or `0.00`) [dimensionless].
- `state_pert_alg`, `state_pert_freq`, `state_sm1_std`, `state_sm2_4_std`: State perturbation algorithm, frequency (`3hr`), and additive std for L1 (`0.004` or `0.00` m³ m⁻³) and L2–L4 (`0.00` m³ m⁻³).
- `obs_pert_alg`, `obs_pert_freq`, `obs_std`: Observation perturbation algorithm, frequency (`6hr`), and additive std (`0.04` m³ m⁻³).
- `pert_bias_corr_config`, `pert_bias_corr_effective`, `wilting_qc_effective`: Configured vs actual runtime Ryu recentering and wilting-point QC state after accounting for binary hardcoding/patches.
- `surf_start_mode`, `surf_restart_first`, `pert_start_mode`, `pert_restart_first`, `surf_rst_interval`, `pert_rst_interval`, `output_interval`: Initialization and output/restart frequencies.
- `binary_in_job`, `binary_tree`, `binary_sha256`, `binary_job_ref`: Executed binary path, source tree, SHA-256 hash, and `job_script:line` citation.
- `unexpected_chunk_param_changes`, `expected_chunk_param_changes`: Parameters changing across monthly/resume chunks within the same run.

### 2. `config_differences.csv` (Part A2)
Complete line-by-line configuration diffs for `ENS_OPL` vs `DA_nocdf` (2017 & 2018), `DA_nocdf` vs `DA_cdf` (2016-01), and initial vs resume configs (`ENS_OPL_2017`, `ENS_OPL_2018`).
- `pair`, `file_a`, `line_a`, `file_b`, `line_b`, `parameter`, `value_a`, `value_b`, `expected_effect`.

### 3. `binaries_and_patches.csv` (Part A4, A5)
Complete audit of all 6 LISF source trees (`src/lisf`, `src/lisf_nowilt`, `src/lisf_ryu`, `src/lisf_corr`, `src/lisf_diag`, `src/lisf_diag_corr`).
- `source_tree`, `binary_lis_path`, `binary_lis_sha256`, `binary_lis_size_bytes` [bytes], `binary_lis_mtime_utc` [ISO-8601 UTC].
- `binary_make_lis_path`, `binary_make_lis_sha256`, `binary_make_lis_mtime_utc`, `lis_equals_make_lis` [bool].
- `compiler_fc`, `fflags`, `cflags`: Exact compiler & flags from `lis/make/configure.lis`.
- `n_modified_source_files_vs_lisf`, `n_added_source_files_vs_lisf`, `n_removed_source_files_vs_lisf`, `modified_source_files`, `added_source_files`, `noahmp_git_lisf_commit`.

### 4. `initial_states_by_member.csv` (Part B3, B5)
Domain-mean water storages per ensemble member (`m01`–`m20`) plus ensemble summary rows (`ens_mean`, `ens_std_of_domain_means`, `ens_min_of_domain_means`, `ens_max_of_domain_means`, `domain_mean_cell_ens_std`) for all 12 distinct initial restart states.
- `run_state`, `init_date`, `member`, `restart_file`.
- `smc_L1_m3m3` .. `smc_L4_m3m3`: Mean volumetric total soil moisture per layer [m³ m⁻³] (thicknesses 100, 300, 600, 1000 mm).
- `soil_moist_mm`: 0–2 m total soil column water [mm].
- `snow_sneqv_mm`: Snow water equivalent `SNEQV` [mm].
- `aquifer_wa_mm`: Unconfined aquifer water `WA` [mm].
- `canopy_canwat_mm`: Total canopy water `CANWAT` [mm].
- `total_storage_mm`: Total column storage `soil_moist_mm + snow_sneqv_mm + aquifer_wa_mm + canopy_canwat_mm` [mm].

### 5. `initial_state_differences.csv` (Part B2)
Member-by-member (or `vs_ens_mean` for `OL_DAIC`) initial state differences across 17 Noah-MP restart variables (`SMC_L1..4`, `SH2O_L1..4`, `SNEQV`, `SNOWH`, `WA`, `WT`, `ZWT`, `CANLIQ`, `CANICE`, `CANWAT`, `LAI`).
- `run_a`, `run_b`, `init_date`, `comparison_mode`, `same_restart_sha256` [bool], `variable`.
- `max_abs_diff`, `mean_abs_diff`, `mean_diff_a_minus_b`: In native variable units (`m³ m⁻³` for `SMC`/`SH2O`; `mm` for `SNEQV`/`WA`/`WT`/`CANLIQ`/`CANICE`/`CANWAT`; `m` for `SNOWH`/`ZWT`; `m² m⁻²` for `LAI`).
- `n_nonzero_diffs`: Number of `(cell × member)` tiles with `|diff| > 0`.
- `file_a`, `file_b`: Compared restart paths relative to `NOAHMP_ROOT`.

### 6. `perturbation_pairing.csv` (Part C1, C2)
Timestamp-by-timestamp exact binary comparison of `LIS_DAPERT_*.bin` records (`ntrmdt` float32 and 35-int `rseed`) across all `320,600` (`16,030 × 20`) tiles for 8 run pairs (`151` pair-dates total).
- `pair`, `timestamp` (`YYYYMMDDHHMM`), `status` (`exact` = 100.0000% identical; `partiel` otherwise), `n_rec_a`, `n_rec_b`.
- `forc_ntrmdt_pct_exact`, `forc_rseed_pct_exact`, `forc_both_pct_exact` [%], `forc_ntrmdt_max_abs_diff` [std normal units].
- `state_ntrmdt_pct_exact`, `state_rseed_pct_exact`, `state_both_pct_exact` [%], `state_ntrmdt_max_abs_diff` [std normal units].
- `obs_both_pct_exact` [%], `file_a`, `file_b`.

### 7. `applied_vs_generated_perturbations.csv` (Part D2, D4)
Combines two structured sections:
- **`section = D2_state_mech_diag`** (March 2018, all 16,030 cells): Per-3h-step mean, std, quantiles (`p05`, `p25`, `p50`, `p75`, `p95`), `min`, `max` [mm per 3h step], `monthly_sum_mm` [mm/month], and `frac_nonzero_pct` [%] for operations `w_pert_state`, `w_ryu_state`, `w_qc_bounds`, `w_midrange_pert`, `w_recenter_setp`, `w_midrange_da`, `w_enkf_incr_applied`, stratified by `layer` (`L1`–`L4`, `Total`), `texture` (7 NorthMor classes), and initial `theta1_class` (`<0.05`, `0.05-0.10`, `0.10-0.20`, `>=0.20` m³ m⁻³).
- **`section = D4_forcing_{prod_buggy_k1,fixed_kf,no_ryu}`** (March & July 2018, 35 validated replay cells): Per-member (`m01`–`m20`) and member-group (`group_1_10`, `group_11_20`, `all_1_20`) generated vs applied forcing multipliers and rainfall biases. Column mapping for `D4_forcing_*` rows: `mean_3h_mm` = generated Rainf multiplier [–]; `std_3h_mm` = applied effective Rainf multiplier [–]; `p05_3h_mm` = generated SWdown multiplier [–]; `p25_3h_mm` = applied effective SWdown multiplier [–]; `p50_3h_mm` = `:00`-step rainfall [mm]; `p75_3h_mm` = full monthly rainfall [mm]; `p95_3h_mm` & `monthly_sum_mm` = monthly rainfall bias vs unperturbed IMERG [mm]; `min_3h_mm` = full monthly bias [%]; `max_3h_mm` = `:00`-step bias [%]; `frac_nonzero_pct` = % of wet `:00` hours clamped to `0.0` [%].

### 8. `tables_3_4_verification.csv` (Validation Criterion)
Line-by-line verification table mapping every audited attribute of V4 Tables 3 and 4 to `confirmé`, `corrigé`, or `non vérifiable` with exact source citations.

### 9. `perturbation_lag_2018_audit.csv` (Complement — Point 1)
Jun–Dec 2018 lag forensics for `ENS_OPL_2018` and `DA_nocdf_nowilt_2018` vs `DA_nocdf`: `rseed`/`ntrmdt` exact match percentages and Pearson correlations before and after advancing the lagged sequence by `+1` draw (`1 hr` forcing, `3 hr` state) via the validated GMAO replay driver.

### 10. `forcing_frequency_validation.csv` (Complement — Point 2)
Validation of actual LIS forcing perturbation frequency (`one_in_four` `:00` steps vs `all_steps`) on the 35 validated cells (March & July 2018) using exact LISF `5×5` IDW `conserv_interp` IMERG and MERRA-2 `SWdown` (`[0, 1600]` W m⁻²) against archived daily `TotalPrecip_tavg` and `SWdown_f_tavg`, plus effective daily inter-member CV (`rain_daily_cv_wet01`, `rain_daily_cv_wet10`, `sw_daily_cv`).

### 11. `ens_2016_2020_monthly_schedule.csv` (Complement — Point 3)
Complete 60-month schedule (`2016-01` to `2020-12`) listing start/end datetimes and surface/perturbation restart files read by `DA_nocdf` and `DA_cdf`, plus target monthly `LIS_DAPERT` timestamps for verifying future `ENS 2016–2020` segments.
"""
    (STEP1_DATA / "README.md").write_text(content, encoding="utf-8")


def main() -> None:
    partA = json.loads((CACHE_DIR / "step1_partA_audit.json").read_text(encoding="utf-8"))
    partB = json.loads((CACHE_DIR / "step1_partB_audit.json").read_text(encoding="utf-8"))
    partC = json.loads((CACHE_DIR / "step1_partC_audit.json").read_text(encoding="utf-8"))
    partD = json.loads((CACHE_DIR / "step1_partD_audit.json").read_text(encoding="utf-8"))
    comp = json.loads((CACHE_DIR / "step1_complement_audit.json").read_text(encoding="utf-8"))

    df_t34 = build_tables_3_4_verification(partA, partB, partC, partD)
    out_t34 = STEP1_DATA / "tables_3_4_verification.csv"
    df_t34.to_csv(out_t34, index=False)
    print(f"[OK] Wrote {out_t34} ({len(df_t34)} rows)")

    write_readme()
    print(f"[OK] Wrote {STEP1_DATA / 'README.md'}")

    make_fig01_pairing_and_oldaic(partB, partC)
    print("[OK] Wrote fig01_perturbation_pairing_and_ol_daic.{png,pdf}")

    make_fig02_state_mechanisms(partD)
    print("[OK] Wrote fig02_state_perturbation_mechanisms_march2018.{png,pdf}")

    make_fig03_offline_replay_k1_bug(partD, comp)
    print("[OK] Wrote fig03_offline_gmao_forcing_chain_and_k1_bug.{png,pdf}")


if __name__ == "__main__":
    main()
