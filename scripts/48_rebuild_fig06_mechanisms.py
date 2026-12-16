#!/usr/bin/env python3
"""
Rebuild Manuscript Figure 6: Water-balance residuals and mechanistic decomposition.

Description:
    Generates the three-panel publication figure manuscript/figures/fig06.{pdf,png}
    at 300 dpi (English labels, Okabe-Ito colorblind-safe palette) strictly from
    validated tables in manuscript/data/existing/:
      (a) Annual domain water-balance residual R = P - ET - Qs - Qsb - dStock
          for 2017 (OL-ref, ENS, DA-NoCDF, DA-NoCDF-noWP) and 2018 (same four
          plus ENS-X and DA-NoCDF-X, which disable state perturbations and
          recentering — and wilting-point QC for DA-NoCDF-X).
      (b) March 2018 domain water-balance residual R across the 7 perturbation/
          recentering sensitivity experiments (OL-ref, NOSTATE, FORC,
          FORC (no rec.), STATE, STATE (no rec.), ENS).
      (c) March 2018 instrumented water-mass added per internal LIS operation
          (perturbation, recentering, bounds clipping, midrange reset, EnKF
          increments) for STATE and FORC with/without recentering, DA-NoCDF,
          and DA-CDF, overlaid with budget-inferred net water added (-R).
Inputs:
    manuscript/data/existing/{water_balance_2017_annual.csv,
    water_balance_corrected_2018_annual.csv, march2018_ryu_test.csv,
    march2018_mechanism_budget_da.csv}.
Outputs:
    manuscript/figures/fig06.pdf;
    manuscript/figures/fig06.png.
Usage:
    python scripts/48_rebuild_fig06_mechanisms.py
Dependencies:
    numpy, pandas, matplotlib; internal module smap_da_limits.paths.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-16    Last modified: 2026-12-16
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO_ROOT = PATHS.repo_root
EXIST_DIR = REPO_ROOT / "manuscript" / "data" / "existing"
FIG_DIR = REPO_ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#1A1A1A",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#7F7F7F",
}


def main() -> None:
    df17 = pd.read_csv(EXIST_DIR / "water_balance_2017_annual.csv")
    df18 = pd.read_csv(EXIST_DIR / "water_balance_corrected_2018_annual.csv")
    df_ryu = pd.read_csv(EXIST_DIR / "march2018_ryu_test.csv").set_index("run")
    df_mech = pd.read_csv(EXIST_DIR / "march2018_mechanism_budget_da.csv")
    df_mech = df_mech[df_mech["region"] == "Domain"].set_index("run")

    # Compute homogeneous residual R = P - ET - Qs - Qsb - dS for BOTH 2017 and 2018
    # (note: water_balance_2017_annual.csv's Residu_mm column includes +Incr_EnKF,
    #  so we recompute R = P - ET - TotalRunoff - Delta_S for strict consistency with 2018)
    ann17 = df17[df17["period"] == "ANNUAL_2017"].set_index("experiment")
    ann18 = df18[df18["period"] == "ANNUAL"].set_index("experiment")

    def r_homog_17(exp: str) -> float:
        r = ann17.loc[exp]
        return float(r["P_mm"] - r["ET_mm"] - r["TotalRunoff_mm"] - r["Delta_S_mm"])

    def r_homog_18(exp: str) -> float:
        return float(ann18.loc[exp, "WaterBalance_Residual_mm"])

    fig = plt.figure(figsize=(15.2, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.15, 1.0], hspace=0.36, wspace=0.22)

    # ==========================================================================
    # PANEL (a): Annual water-balance residual R (2017 dry vs 2018 wet)
    # ==========================================================================
    ax_a = fig.add_subplot(gs[0, 0])

    exps_a = [
        ("OL_DAIC", "OL-ref", True, True, OI["grey"]),
        ("ENS_OPL", "ENS", True, True, OI["orange"]),
        ("ENS_corr", "ENS-X", False, True, OI["sky"]),
        ("DA_nocdf", "DA-NoCDF", True, True, OI["vermilion"]),
        ("DA_nocdf_nowilt", "DA-NoCDF-noWP", True, True, OI["purple"]),
        ("DA_corr", "DA-NoCDF-X", False, True, OI["blue"]),
    ]

    x_a = np.arange(len(exps_a))
    w_a = 0.36
    ax_a.axhline(0.0, color="#222222", lw=0.9)

    for i, (ek, lbl, has17, has18, col) in enumerate(exps_a):
        if has17:
            v17 = r_homog_17(ek)
            b17 = ax_a.bar(i - w_a / 2, v17, w_a, color=col, alpha=0.52, edgecolor="#222222", lw=0.7, hatch="///")
            va = "bottom" if v17 >= 0 else "top"
            dy = 3.5 if v17 >= 0 else -4.0
            ax_a.text(i - w_a / 2, v17 + dy, f"{v17:+.1f}", ha="center", va=va, fontsize=7.2, rotation=90)
        if has18:
            x_pos = i + w_a / 2 if has17 else i
            v18 = r_homog_18(ek)
            b18 = ax_a.bar(x_pos, v18, w_a, color=col, edgecolor="#222222", lw=0.8)
            va = "bottom" if v18 >= 0 else "top"
            dy = 3.5 if v18 >= 0 else -4.0
            ax_a.text(x_pos, v18 + dy, f"{v18:+.1f}", ha="center", va=va, fontsize=7.2, fontweight="bold", rotation=90)

    # Custom year legend (hatched = 2017 dry, solid = 2018 wet)
    from matplotlib.patches import Patch
    leg_a = [
        Patch(facecolor="#888888", alpha=0.52, edgecolor="#222222", hatch="///", label="2017 (dry year)"),
        Patch(facecolor="#444444", edgecolor="#222222", label="2018 (wet year)"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([e[1] for e in exps_a], rotation=20, ha="right")
    ax_a.set_ylabel("Annual residual $R$ (mm yr$^{-1}$)")
    ax_a.set_ylim(-118, 198)
    ax_a.set_title("(a) Annual water-balance residual $R = P - ET - Q - \\Delta S$ (2017 vs. 2018)")
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_a.text(
        0.98, 0.03,
        "$R < 0$: net water added  |  $R > 0$: net water removed\nENS-X: no state pert., no recentering; DA-NoCDF-X: also no WP filter",
        transform=ax_a.transAxes, fontsize=7.1, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", alpha=0.92, edgecolor="#BBBBBB", lw=0.6),
    )

    # ==========================================================================
    # PANEL (b): March 2018 water-balance residual R across 7 ensemble tests
    # ==========================================================================
    ax_b = fig.add_subplot(gs[0, 1])

    runs_b = [
        ("OL_DAIC", "OL-ref", OI["grey"]),
        ("NOSTATE", "NOSTATE", OI["sky"]),
        ("FORC", "FORC", OI["blue"]),
        ("FORC_noRyu", "FORC\n(no rec.)", OI["green"]),
        ("STATE", "STATE", OI["orange"]),
        ("STATE_noRyu", "STATE\n(no rec.)", OI["vermilion"]),
        ("ENS", "ENS", OI["purple"]),
    ]
    x_b = np.arange(len(runs_b))
    vals_b = [float(df_ryu.loc[rk, "Residu_mm"]) for rk, _, _ in runs_b]
    cols_b = [c for _, _, c in runs_b]

    ax_b.axhline(0.0, color="#222222", lw=0.9)
    bars_b = ax_b.bar(x_b, vals_b, width=0.62, color=cols_b, edgecolor="#222222", lw=0.7)
    for b, v in zip(bars_b, vals_b):
        va = "bottom" if v >= 0 else "top"
        dy = 0.55 if v >= 0 else -0.65
        ax_b.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=7.8, fontweight="bold")

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([r[1] for r in runs_b], fontsize=8.0)
    ax_b.set_ylabel("March 2018 residual $R$ (mm month$^{-1}$)")
    ax_b.set_ylim(-27.5, 4.5)
    ax_b.set_title("(b) March 2018 residual $R$: forcing vs. state perturbations & recentering")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.45)

    # ==========================================================================
    # PANEL (c): March 2018 water added by operation (instrumented LISF runs)
    # ==========================================================================
    ax_c = fig.add_subplot(gs[1, :])

    runs_c = [
        ("STATE", "ENS_STATE_201803"),
        ("STATE\n(no rec.)", "ENS_STATE_201803_noRyu"),
        ("FORC", "ENS_FORC_201803"),
        ("FORC\n(no rec.)", "ENS_FORC_201803_noRyu"),
        ("DA-NoCDF", "DA_nocdf_201803_diag"),
        ("DA-CDF", "DA_cdf_201803_diag"),
    ]
    x_c = np.arange(len(runs_c))

    # Extract 5 operations (mm added to soil column during March 2018)
    ops = [
        ("State perturbation", lambda r: float(r["w_pert_mm"]), OI["yellow"], ""),
        ("Recentering (Ryu + setsoilm)", lambda r: float(r["w_ryu_mm"]) + float(r["w_rec_mm"]), OI["blue"], ""),
        ("Bounds clipping (QC)", lambda r: float(r["w_qc_mm"]), OI["green"], ""),
        ("Midrange reset", lambda r: float(r["w_mid_pert_mm"]) + float(r["w_mid_da_mm"]), OI["vermilion"], ""),
        ("EnKF increments", lambda r: float(r["w_incr_mm"]), OI["purple"], "//"),
    ]

    w_c = 0.155
    offs_c = (np.arange(len(ops)) - 2.0) * w_c
    ax_c.axhline(0.0, color="#222222", lw=0.9)

    for (op_lbl, fn, col, hatch), off in zip(ops, offs_c):
        vals = [fn(df_mech.loc[rkey]) for _, rkey in runs_c]
        bars = ax_c.bar(x_c + off, vals, w_c, label=op_lbl, color=col, edgecolor="#222222", lw=0.65, hatch=hatch)
        for b, v in zip(bars, vals):
            if abs(v) >= 0.8:
                va = "bottom" if v >= 0 else "top"
                dy = 2.0 if v >= 0 else -2.2
                ax_c.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.1f}",
                          ha="center", va=va, fontsize=7.0, rotation=90)

    # Overlay budget-inferred net water added (-R) as prominent diamond markers
    minus_r_vals = [float(df_mech.loc[rkey, "minus_R_mm"]) for _, rkey in runs_c]
    ax_c.scatter(x_c, minus_r_vals, s=58, marker="D", facecolor="white", edgecolor=OI["black"], linewidth=1.6,
                 zorder=6, label="Net water added ($-R$, water balance)")
    for xi, mr in zip(x_c, minus_r_vals):
        ax_c.annotate(
            f"$-R$={mr:+.1f}",
            xy=(xi, mr), xytext=(xi + 0.24, mr + (6.5 if xi < 4 else 4.0)),
            fontsize=7.3, fontweight="bold", color=OI["black"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="#777777", lw=0.5),
            zorder=7,
        )

    ax_c.axvline(3.5, color="#888888", lw=0.9, ls=":")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([r[0] for r in runs_c], fontsize=8.8)
    ax_c.set_ylabel("Water added to soil column (mm month$^{-1}$)")
    ax_c.set_ylim(-94, 104)
    ax_c.set_title("(c) March 2018 water-mass budget by internal LIS operation (domain mean, instrumented runs)")
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_c.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0)

    png_path = FIG_DIR / "fig06.png"
    pdf_path = FIG_DIR / "fig06.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Rebuilt {png_path} and {pdf_path} (300 dpi)")


if __name__ == "__main__":
    main()
