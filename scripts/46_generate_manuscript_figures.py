#!/usr/bin/env python3
"""
Generate all seven publication-quality manuscript figures (PDF and PNG, 300 dpi).

Description:
    Reads strictly from verified tables in manuscript/data/ and caches in
    results/caches/ (zero ABH station/streamflow data, zero internal code names
    in legends) to produce colorblind-safe, English-labeled figures:
      - fig01: Study domain elevation, soil texture, and 2016-2020 mean annual precip.
      - fig02: Wilting-point QC rejection maps (MAM & JJA) and texture bar chart.
      - fig03: Monthly observation selection effect by soil texture.
      - fig04: Drydown timescale (tau) and floor (p5) by texture, and tau vs clay.
      - fig05: Seasonal archived increments, water-budget response, and gap (2016-2020).
      - fig06: 2018 mechanistic decomposition of perturbations, recentering, and filter.
      - fig07: ET evaluation against GLEAM v4.3a (2016-2020) and WaPOR v3 (2018-2020).
Inputs:
    manuscript/data/{rejection_by_texture_season.csv, selection_effect.csv,
    drydown_by_texture_season.csv, water_budget_2016_2020.csv,
    water_budget_2018_domain.csv, et_evaluation.csv};
    results/caches/{domain_climatology_2016_2020.npz, smap_rejection_maps_2016_2020.npz,
    et_monthly_series_2016_2020.csv};
    results/drydown_and_qc/tau_vs_clay_slopes_bootstrap.csv.
Outputs:
    manuscript/figures/fig01.{pdf,png} through manuscript/figures/fig07.{pdf,png}.
Usage:
    python scripts/46_generate_manuscript_figures.py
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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO_ROOT = PATHS.repo_root
DATA_DIR = REPO_ROOT / "manuscript" / "data"
FIG_DIR = REPO_ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches")
DRYDOWN_DIR = PATHS.out_key("drydown_and_qc")

# Global typography and clean publication aesthetics
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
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
    "indigo": "#332288",
}

ACTIVE_TEX_IDS = [1, 3, 4, 6, 7, 9, 12]
TEX_SHORT = {
    "Sand": "Sand",
    "Sandy Loam": "Sandy\nLoam",
    "Silt Loam": "Silt\nLoam",
    "Loam": "Loam",
    "Sandy Clay Loam": "Sandy\nClay Loam",
    "Clay Loam": "Clay\nLoam",
    "Clay": "Clay",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    png_path = FIG_DIR / f"{name}.png"
    pdf_path = FIG_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {png_path.name} and {pdf_path.name}")


def format_geo_axes(ax, lon, lat, show_ylabel=True):
    ax.set_xlim(float(lon.min()), float(lon.max()))
    ax.set_ylim(float(lat.min()), float(lat.max()))
    ax.set_xticks([-10, -8, -6, -4, -2])
    ax.set_xticklabels(["10°W", "8°W", "6°W", "4°W", "2°W"])
    ax.set_yticks([30, 32, 34, 36])
    ax.set_yticklabels(["30°N", "32°N", "34°N", "36°N"])
    ax.set_xlabel("Longitude")
    if show_ylabel:
        ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.55, color="#555555")
    ax.set_facecolor("#DCE8F2")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.7)


# ==============================================================================
# FIGURE 1: Study domain (elevation, soil texture, mean annual precipitation)
# ==============================================================================
def make_fig01():
    d = np.load(CACHE_DIR / "domain_climatology_2016_2020.npz")
    lat = d["lat"]
    lon = d["lon"]
    land = d["landmask"].astype(bool)
    elev = np.where(land, d["elev_m"], np.nan)
    tex = d["tex"]
    p_ann = np.where(land, d["p_annual_mean_mm"], np.nan)

    fig = plt.figure(figsize=(15.5, 4.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.22)

    # (a) Elevation
    ax_a = fig.add_subplot(gs[0, 0])
    cmap_e = plt.get_cmap("cividis").copy()
    cmap_e.set_bad("#DCE8F2")
    im_e = ax_a.pcolormesh(lon, lat, elev, cmap=cmap_e, vmin=0, vmax=2600, shading="auto")
    format_geo_axes(ax_a, lon, lat, show_ylabel=True)
    ax_a.set_title("(a) Elevation (GTOPO30)")
    cb_a = fig.colorbar(im_e, ax=ax_a, orientation="horizontal", pad=0.17, fraction=0.055, extend="max")
    cb_a.set_label("Elevation (m a.s.l.)")
    ax_a.text(
        0.03, 0.96,
        f"Land cells: {int(land.sum()):,}\nMean: {np.nanmean(elev):.0f} m\nMax: {np.nanmax(elev):.0f} m",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="#999999", lw=0.6),
    )

    # (b) Soil texture (7 active classes, Paul Tol / Okabe-Ito distinct colors)
    ax_b = fig.add_subplot(gs[0, 1])
    tex_idx = np.full(tex.shape, np.nan)
    tex_labels = [
        (1, "Sand", "#F0E442"),
        (3, "Sandy Loam", "#E69F00"),
        (4, "Silt Loam", "#56B4E9"),
        (6, "Loam", "#009E73"),
        (7, "Sandy Clay Loam", "#CC79A7"),
        (9, "Clay Loam", "#0072B2"),
        (12, "Clay", "#D55E00"),
    ]
    colors_tex = [c for _, _, c in tex_labels]
    cmap_t = ListedColormap(colors_tex)
    cmap_t.set_bad("#DCE8F2")
    bounds_t = np.arange(-0.5, len(tex_labels) + 0.5, 1.0)
    norm_t = BoundaryNorm(bounds_t, cmap_t.N)

    patches = []
    n_land = int(land.sum())
    for k, (tid, tname, col) in enumerate(tex_labels):
        m_t = land & (tex == tid)
        tex_idx[m_t] = k
        pct = 100.0 * m_t.sum() / n_land
        patches.append(mpatches.Patch(facecolor=col, edgecolor="#333333", linewidth=0.5, label=f"{tname} ({pct:.1f}%)"))

    ax_b.pcolormesh(lon, lat, tex_idx, cmap=cmap_t, norm=norm_t, shading="auto")
    format_geo_axes(ax_b, lon, lat, show_ylabel=False)
    ax_b.set_title("(b) Dominant soil texture (STATSGO+FAO)")
    ax_b.legend(
        handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.17),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6,
        handlelength=1.2, columnspacing=0.9,
    )

    # (c) Mean annual precipitation 2016-2020
    ax_c = fig.add_subplot(gs[0, 2])
    cmap_p = plt.get_cmap("YlGnBu").copy()
    cmap_p.set_bad("#DCE8F2")
    im_p = ax_c.pcolormesh(lon, lat, p_ann, cmap=cmap_p, vmin=0, vmax=750, shading="auto")
    format_geo_axes(ax_c, lon, lat, show_ylabel=False)
    ax_c.set_title("(c) Mean annual precipitation (2016–2020)")
    cb_c = fig.colorbar(im_p, ax=ax_c, orientation="horizontal", pad=0.17, fraction=0.055, extend="max")
    cb_c.set_label("Annual precipitation (mm yr$^{-1}$)")
    ax_c.text(
        0.03, 0.96,
        f"Domain mean: {np.nanmean(p_ann):.0f} mm yr$^{{-1}}$\nRange: {np.nanmin(p_ann):.0f}–{np.nanmax(p_ann):.0f} mm yr$^{{-1}}$",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="#999999", lw=0.6),
    )

    save_fig(fig, "fig01")


# ==============================================================================
# FIGURE 2: Wilting-point rejection maps (MAM & JJA) and bars by texture
# ==============================================================================
def make_fig02():
    npz = np.load(CACHE_DIR / "smap_rejection_maps_2016_2020.npz")
    lat = npz["lat"]
    lon = npz["lon"]
    land = npz["landmask"].astype(bool)

    df_rej = pd.read_csv(DATA_DIR / "rejection_by_texture_season.csv")

    def season_rate(prefix: str, m0_list: list[int]) -> np.ndarray:
        wlt = np.sum(npz[f"{prefix}_wilt_rej_true"][m0_list], axis=0)
        r1 = np.sum(npz[f"{prefix}_r1_valid"][m0_list], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(land & (r1 > 0), 100.0 * wlt / r1, np.nan)
        return rate

    maps_data = [
        ("da_nocdf", [2, 3, 4], "(a) SMAP DA (raw) — Spring (MAM)"),
        ("da_nocdf", [5, 6, 7], "(b) SMAP DA (raw) — Summer (JJA)"),
        ("da_cdf", [2, 3, 4], "(c) SMAP DA (CDF-matched) — Spring (MAM)"),
        ("da_cdf", [5, 6, 7], "(d) SMAP DA (CDF-matched) — Summer (JJA)"),
    ]

    fig = plt.figure(figsize=(13.5, 11.2))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 1.05], hspace=0.34, wspace=0.14)

    levels = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#DCE8F2")
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)

    im_ref = None
    for idx, (pref, mlist, title) in enumerate(maps_data):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs[r, c])
        # Paint landmask light grey first so land pixels without valid SMAP retrievals are distinct from ocean
        land_bg = np.where(land, 1.0, np.nan)
        ax.pcolormesh(lon, lat, land_bg, cmap=ListedColormap(["#D9D9D9"]), shading="auto", zorder=1)
        arr = season_rate(pref, mlist)
        cmap_m = plt.get_cmap("YlOrRd").copy()
        cmap_m.set_bad(alpha=0.0)
        im_ref = ax.pcolormesh(lon, lat, arr, cmap=cmap_m, norm=norm, shading="auto", zorder=2)
        format_geo_axes(ax, lon, lat, show_ylabel=(c == 0))
        ax.set_title(title)
        exp_key = "DA_NoCDF" if pref == "da_nocdf" else "DA_CDF"
        s_key = "MAM" if mlist[0] == 2 else "JJA"
        dom_val = df_rej[(df_rej["experiment"] == exp_key) & (df_rej["season"] == s_key) & (df_rej["texture"] == "Domain")]["wilt_rejection_pct"].iloc[0]
        ax.text(
            0.03, 0.95, f"Domain mean: {dom_val:.1f}%",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.3, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9, edgecolor="#888888", lw=0.6),
        )

    # Colorbar positioned cleanly on the right side of rows 0-1
    cax = fig.add_axes([0.92, 0.43, 0.018, 0.44])
    cb = fig.colorbar(im_ref, cax=cax, ticks=levels)
    cb.set_label("Valid SMAP retrievals rejected by wilting filter (%)")

    # (e) Bar chart by texture
    ax_e = fig.add_subplot(gs[2, :])
    df_tex = df_rej[df_rej["soil_id"].isin(ACTIVE_TEX_IDS)].copy()
    tex_order = ["Sand", "Sandy Loam", "Silt Loam", "Loam", "Sandy Clay Loam", "Clay Loam", "Clay"]
    x = np.arange(len(tex_order))
    w = 0.19

    series = [
        ("DA_NoCDF", "MAM", "SMAP DA (raw) — MAM", OI["vermilion"], ""),
        ("DA_NoCDF", "JJA", "SMAP DA (raw) — JJA", OI["orange"], ""),
        ("DA_CDF", "MAM", "SMAP DA (CDF-matched) — MAM", OI["blue"], "//"),
        ("DA_CDF", "JJA", "SMAP DA (CDF-matched) — JJA", OI["purple"], "//"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (exp_k, s_k, lbl, col, hatch), off in zip(series, offsets):
        sub = df_tex[(df_tex["experiment"] == exp_k) & (df_tex["season"] == s_k)].set_index("texture")
        vals = [float(sub.loc[t, "wilt_rejection_pct"]) for t in tex_order]
        bars = ax_e.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch)
        for b, v in zip(bars, vals):
            if v >= 2.0:
                ax_e.text(
                    b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.0, rotation=90,
                )

    meta = df_tex[(df_tex["experiment"] == "DA_NoCDF") & (df_tex["season"] == "Annual")].set_index("texture")
    xlabels = [
        f"{TEX_SHORT[t]}\n(n={int(meta.loc[t, 'n_cells']):,}, $\\theta_{{w}}$={meta.loc[t, 'smcwlt_m3m3']:.3f})"
        for t in tex_order
    ]
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(xlabels, fontsize=8.2)
    ax_e.set_ylabel("Wilting-point rejection (%)")
    ax_e.set_ylim(0, 128)
    ax_e.set_yticks([0, 20, 40, 60, 80, 100])
    ax_e.set_title("(e) Wilting-point rejection rate by soil texture (2016–2020, % of read-valid retrievals)")
    ax_e.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax_e.legend(loc="upper center", ncol=4, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.3)

    save_fig(fig, "fig02")


# ==============================================================================
# FIGURE 3: Observation selection effect by month and soil texture
# ==============================================================================
def make_fig03():
    df = pd.read_csv(DATA_DIR / "selection_effect.csv")
    months = np.arange(1, 13)
    m_lbls = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"wspace": 0.24})

    # (a) Domain mean: All vs Accepted SMAP - OL
    dom = df[df["texture"] == "Domain"].sort_values("month")
    y_all = dom["mean_all_minus_ol_m3m3"].values
    y_acc = dom["mean_accepted_minus_ol_m3m3"].values

    ax_a.axhline(0.0, color="#444444", linewidth=0.9, linestyle=":")
    ax_a.fill_between(months, y_all, y_acc, color=OI["sky"], alpha=0.28, label="Wet selection shift (Accepted − All)")
    ax_a.plot(months, y_all, color=OI["vermilion"], linestyle="--", marker="o", linewidth=2.0, markersize=5.5,
              label="All valid SMAP retrievals − Open-Loop")
    ax_a.plot(months, y_acc, color=OI["blue"], linestyle="-", marker="s", linewidth=2.1, markersize=5.5,
              label="QC-accepted SMAP retrievals − Open-Loop")
    ax_a.set_xticks(months)
    ax_a.set_xticklabels(m_lbls)
    ax_a.set_xlabel("Month")
    ax_a.set_ylabel("Mean SMAP − Open-Loop difference (m$^3$ m$^{-3}$)")
    ax_a.set_title("(a) Domain-mean observation departure before and after QC")
    ax_a.grid(True, linestyle="--", alpha=0.45)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.0)

    # Annotate peak selection shift cleanly inside panel (a)
    peak_i = int(np.argmax(y_acc - y_all))
    peak_m = months[peak_i]
    peak_d = y_acc[peak_i] - y_all[peak_i]
    ax_a.set_ylim(-0.068, 0.044)
    ax_a.annotate(
        f"Peak shift (Jul): +{peak_d:.3f} m$^3$ m$^{{-3}}$",
        xy=(peak_m, 0.5 * (y_all[peak_i] + y_acc[peak_i])),
        xytext=(1.4, 0.028),
        fontsize=8.3, fontweight="bold", color=OI["blue"],
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    # (b) Selection effect (Accepted - All) by texture
    tex_styles = [
        ("Domain", OI["black"], "-", "o", 2.4),
        ("Loam", OI["green"], "-", "s", 1.8),
        ("Clay Loam", OI["blue"], "--", "^", 1.7),
        ("Clay", OI["vermilion"], "-.", "D", 1.7),
        ("Sandy Loam", OI["orange"], "-", "v", 1.6),
        ("Silt Loam", OI["purple"], ":", "P", 1.6),
        ("Sandy Clay Loam", OI["sky"], "--", "X", 1.5),
        ("Sand", OI["grey"], ":", ".", 1.4),
    ]
    ax_b.axhline(0.0, color="#444444", linewidth=0.9, linestyle=":")
    for tname, col, ls, mk, lw in tex_styles:
        sub = df[df["texture"] == tname].sort_values("month")
        vals = sub["selection_effect_m3m3"].values
        lbl = "Domain mean" if tname == "Domain" else tname
        ax_b.plot(months, vals, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)

    ax_b.set_xticks(months)
    ax_b.set_xticklabels(m_lbls)
    ax_b.set_xlabel("Month")
    ax_b.set_ylabel("Selection effect: Accepted − All (m$^3$ m$^{-3}$)")
    ax_b.set_ylim(-0.008, 0.162)
    ax_b.set_title("(b) Monthly QC selection effect by soil texture")
    ax_b.grid(True, linestyle="--", alpha=0.45)
    ax_b.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

    save_fig(fig, "fig03")


# ==============================================================================
# FIGURE 4: Drydown tau & floor by texture (SMAP vs OL) and tau vs clay
# ==============================================================================
def make_fig04():
    df = pd.read_csv(DATA_DIR / "drydown_by_texture_season.csv")
    df_slopes = pd.read_csv(DRYDOWN_DIR / "tau_vs_clay_slopes_bootstrap.csv")

    mam = df[(df["season"] == "MAM") & (df["soil_id"].isin(ACTIVE_TEX_IDS))].sort_values("clay_pct").reset_index(drop=True)
    x = np.arange(len(mam))
    xlabels = [f"{TEX_SHORT[t]}\n({c:.0f}%)" for t, c in zip(mam["texture"], mam["clay_pct"])]

    fig = plt.figure(figsize=(15.8, 5.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 1.1, 1.0], wspace=0.28)

    # (a) Drydown timescale tau (log scale for clean visibility of Sand=30.6 d & SMAP=0.9-3.4 d)
    ax_a = fig.add_subplot(gs[0, 0])
    w = 0.34
    s_yerr = [mam["tau_smap_median_d"] - mam["tau_smap_ci95_low_d"], mam["tau_smap_ci95_high_d"] - mam["tau_smap_median_d"]]
    o_yerr = [mam["tau_ol_median_d"] - mam["tau_ol_ci95_low_d"], mam["tau_ol_ci95_high_d"] - mam["tau_ol_median_d"]]

    ax_a.bar(x - w / 2, mam["tau_smap_median_d"], w, color=OI["blue"], edgecolor="#222222", lw=0.6, label="SMAP (uncensored)")
    ax_a.errorbar(x - w / 2, mam["tau_smap_median_d"], yerr=s_yerr, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)

    ax_a.bar(x + w / 2, mam["tau_ol_median_d"], w, color=OI["vermilion"], edgecolor="#222222", lw=0.6, label="Open-Loop")
    ax_a.errorbar(x + w / 2, mam["tau_ol_median_d"], yerr=o_yerr, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)

    for xi, (hi, rat) in enumerate(zip(mam["tau_ol_ci95_high_d"], mam["tau_ratio_ol_over_smap"])):
        ax_a.text(xi + w / 2, hi * 1.12, f"{rat:.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=OI["vermilion"])

    ax_a.set_yscale("log")
    ax_a.set_ylim(0.5, 75.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(xlabels, fontsize=7.8)
    ax_a.set_xlabel("Soil texture (nominal clay %)")
    ax_a.set_ylabel("Median drydown timescale $\\tau$ (days, log scale)")
    ax_a.set_title("(a) Spring (MAM) drydown timescale $\\tau$")
    ax_a.grid(True, axis="y", which="both", linestyle="--", alpha=0.4)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    # (b) Drydown floor (5th percentile p5) + wilting-point threshold
    ax_b = fig.add_subplot(gs[0, 1])
    ps_yerr = [mam["floor_p5_smap_median_m3m3"] - mam["floor_p5_smap_ci95_low_m3m3"],
               mam["floor_p5_smap_ci95_high_m3m3"] - mam["floor_p5_smap_median_m3m3"]]
    po_yerr = [mam["floor_p5_ol_median_m3m3"] - mam["floor_p5_ol_ci95_low_m3m3"],
               mam["floor_p5_ol_ci95_high_m3m3"] - mam["floor_p5_ol_median_m3m3"]]

    ax_b.bar(x - w / 2, mam["floor_p5_smap_median_m3m3"], w, color=OI["blue"], edgecolor="#222222", lw=0.6, label="SMAP 5th pct.")
    ax_b.errorbar(x - w / 2, mam["floor_p5_smap_median_m3m3"], yerr=ps_yerr, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)
    ax_b.bar(x + w / 2, mam["floor_p5_ol_median_m3m3"], w, color=OI["vermilion"], edgecolor="#222222", lw=0.6, label="Open-Loop 5th pct.")
    ax_b.errorbar(x + w / 2, mam["floor_p5_ol_median_m3m3"], yerr=po_yerr, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.5)

    ax_b.plot(x, mam["smcwlt_m3m3"] + 0.02, color=OI["black"], marker="D", linestyle="--", linewidth=1.3, markersize=5.0,
              label="QC cutoff ($\\theta_{w} + 0.02$)")
    ax_b.plot(x, mam["smcwlt_m3m3"], color=OI["grey"], marker="_", linestyle=":", linewidth=1.2, markersize=8.0,
              label="Wilting point ($\\theta_{w}$)")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(xlabels, fontsize=7.8)
    ax_b.set_xlabel("Soil texture (nominal clay %)")
    ax_b.set_ylabel("5th-percentile surface soil moisture (m$^3$ m$^{-3}$)")
    ax_b.set_ylim(0, 0.21)
    ax_b.set_title("(b) Spring (MAM) drydown floor vs. wilting cutoff")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

    # (c) tau vs clay fraction (%)
    ax_c = fig.add_subplot(gs[0, 2])
    clay = mam["clay_pct"].values
    # Exclude Sand outlier only for linear visual guide or plot all 7 with clean annotation
    ax_c.errorbar(clay, mam["tau_smap_median_d"], yerr=s_yerr, fmt="o-", color=OI["blue"], lw=1.6, markersize=6, capsize=3,
                  label="SMAP (uncensored)")
    ax_c.errorbar(clay, mam["tau_ol_median_d"], yerr=o_yerr, fmt="s-", color=OI["vermilion"], lw=1.6, markersize=6, capsize=3,
                  label="Open-Loop")

    # Add bootstrap slope summary from tau_vs_clay_slopes_bootstrap.csv (MAM Baseline N>=3)
    sl_mam = df_slopes[(df_slopes["subset"] == "Baseline (N>=3)") & (df_slopes["season"] == "MAM")].iloc[0]
    box_txt = (
        "Event-level slope (d per 100% clay):\n"
        f"  SMAP: {sl_mam['slope_smap']:+.2f} [{sl_mam['slope_smap_ci95_low']:+.2f}, {sl_mam['slope_smap_ci95_high']:+.2f}]\n"
        f"  Open-Loop: {sl_mam['slope_ol']:+.2f} [{sl_mam['slope_ol_ci95_low']:+.2f}, {sl_mam['slope_ol_ci95_high']:+.2f}]"
    )
    ax_c.text(
        0.97, 0.96, box_txt, transform=ax_c.transAxes, va="top", ha="right", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#999999", lw=0.6),
    )

    ax_c.set_xlabel("Nominal clay fraction (%)")
    ax_c.set_ylabel("Median drydown timescale $\\tau$ (days)")
    ax_c.set_xlim(0, 63)
    ax_c.set_ylim(0, 47)
    ax_c.set_title("(c) Drydown timescale vs. clay content (MAM)")
    ax_c.grid(True, linestyle="--", alpha=0.45)
    ax_c.legend(loc="center right", bbox_to_anchor=(0.98, 0.58), frameon=True, facecolor="white", edgecolor="#CCCCCC")

    save_fig(fig, "fig04")


# ==============================================================================
# FIGURE 5: Archived increments, water-budget response, and gap by season
# ==============================================================================
def make_fig05():
    df = pd.read_csv(DATA_DIR / "water_budget_2016_2020.csv")
    df_mean = df[df["year"] == "2016-2020_mean"].copy()

    seasons = ["DJF", "MAM", "JJA", "SON", "Annual"]
    x = np.arange(len(seasons))
    w = 0.25

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=True, gridspec_kw={"wspace": 0.12})

    panels = [
        (ax_a, "DA_NoCDF", "(a) SMAP DA (raw) — 2016–2020 mean"),
        (ax_b, "DA_CDF", "(b) SMAP DA (CDF-matched) — 2016–2020 mean"),
    ]

    for ax, exp_key, title in panels:
        sub = df_mean[df_mean["experiment"] == exp_key].set_index("season")
        inc = [float(sub.loc[s, "Incr_Col_mm"]) for s in seasons]
        resp = [float(sub.loc[s, "Response_mm"]) for s in seasons]
        gap = [float(sub.loc[s, "Gap_Response_minus_Incr_mm"]) for s in seasons]

        ax.axhline(0.0, color="#222222", linewidth=0.9)
        ax.axvline(3.5, color="#888888", linewidth=0.8, linestyle=":")

        b1 = ax.bar(x - w, inc, w, color=OI["blue"], edgecolor="#222222", lw=0.6, label="Archived column increments")
        b2 = ax.bar(x, resp, w, color=OI["vermilion"], edgecolor="#222222", lw=0.6,
                    label="Water-budget response ($\\Delta$ET+$\\Delta$Q$_s$+$\\Delta$Q$_{sb}$+$\\Delta$S$-\\Delta$P)")
        b3 = ax.bar(x + w, gap, w, color=OI["green"], edgecolor="#222222", lw=0.6, hatch="//",
                    label="Gap (Response − Increments)")

        for bars in (b1, b2, b3):
            for b in bars:
                v = b.get_height()
                va = "bottom" if v >= 0 else "top"
                dy = 2.2 if v >= 0 else -2.5
                ax.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.1f}",
                        ha="center", va=va, fontsize=7.0, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(seasons)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax_a.set_ylabel("Water-mass change (mm per season or mm yr$^{-1}$)")
    ax_a.set_ylim(-135, 165)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3,
               frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.8)

    save_fig(fig, "fig05")


# ==============================================================================
# FIGURE 6: 2018 perturbation, recentering, and wilting-filter decomposition
# ==============================================================================
def make_fig06():
    df = pd.read_csv(DATA_DIR / "water_budget_2018_domain.csv")
    ann = df[df["season"] == "Annual"].set_index("experiment")

    terms = ["ET_mm", "Qs_mm", "Qsb_mm", "dStock_mm"]
    t_labels = ["Evapotranspiration\n($\\Delta$ET)", "Surface runoff\n($\\Delta$Q$_s$)", "Baseflow\n($\\Delta$Q$_{sb}$)", "Total storage\n($\\Delta$Stock)"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"wspace": 0.22})

    # (a) Differences vs Deterministic control (OL_DAIC)
    exps = [
        ("ENS_OPL", "Perturbed ensemble (recentering ON)", OI["orange"], ""),
        ("ENS_corr", "Corrected ensemble (recentering OFF)", OI["sky"], ""),
        ("DA_nocdf", "SMAP DA (raw, recentering ON)", OI["vermilion"], ""),
        ("DA_nocdf_nowilt", "DA without wilting filter (recentering ON)", OI["purple"], "//"),
        ("DA_corr", "Corrected DA (no filter, recentering OFF)", OI["blue"], "//"),
    ]
    x = np.arange(len(terms))
    w = 0.155
    offs = (np.arange(len(exps)) - 2.0) * w

    ax_a.axhline(0.0, color="#222222", linewidth=0.9)
    for (ek, lbl, col, hatch), off in zip(exps, offs):
        vals = [float(ann.loc[ek, t] - ann.loc["OL_DAIC", t]) for t in terms]
        bars = ax_a.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#222222", lw=0.6, hatch=hatch)
        for b, v in zip(bars, vals):
            if abs(v) >= 1.5:
                va = "bottom" if v >= 0 else "top"
                dy = 1.6 if v >= 0 else -1.8
                ax_a.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.1f}",
                          ha="center", va=va, fontsize=6.6, rotation=90)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(t_labels)
    ax_a.set_ylabel("2018 change vs. deterministic control (mm yr$^{-1}$)")
    ax_a.set_ylim(-148, 128)
    ax_a.set_title("(a) 2018 flux and storage changes vs. deterministic control")
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

    # (b) Pairwise isolated mechanism contrasts
    contrasts = [
        ("Perturbations + recentering\n(Perturbed ens. − Control)", "ENS_OPL", "OL_DAIC", OI["orange"]),
        ("Removing state pert. & recentering\n(Corrected ens. − Perturbed ens.)", "ENS_corr", "ENS_OPL", OI["sky"]),
        ("Pure assimilation (corrected)\n(Corrected DA − Corrected ens.)", "DA_corr", "ENS_corr", OI["blue"]),
        ("Disabling wilting filter\n(DA no filter − DA raw)", "DA_nocdf_nowilt", "DA_nocdf", OI["purple"]),
    ]
    w2 = 0.19
    offs2 = (np.arange(len(contrasts)) - 1.5) * w2
    ax_b.axhline(0.0, color="#222222", linewidth=0.9)
    for (lbl, e1, e2, col), off in zip(contrasts, offs2):
        vals = [float(ann.loc[e1, t] - ann.loc[e2, t]) for t in terms]
        bars = ax_b.bar(x + off, vals, w2, label=lbl, color=col, edgecolor="#222222", lw=0.6)
        for b, v in zip(bars, vals):
            if abs(v) >= 1.2:
                va = "bottom" if v >= 0 else "top"
                dy = 2.0 if v >= 0 else -2.5
                ax_b.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.1f}",
                          ha="center", va=va, fontsize=6.8, rotation=90)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(t_labels)
    ax_b.set_ylabel("Isolated mechanism effect (mm yr$^{-1}$)")
    ax_b.set_ylim(-148, 128)
    ax_b.set_title("(b) Isolated effects of perturbations, recentering, DA, and QC filter")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.3)

    save_fig(fig, "fig06")


# ==============================================================================
# FIGURE 7: ET evaluation vs GLEAM v4.3a and FAO WaPOR v3
# ==============================================================================
def make_fig07():
    df_et = pd.read_csv(DATA_DIR / "et_evaluation.csv")
    df_ts = pd.read_csv(CACHE_DIR / "et_monthly_series_2016_2020.csv")

    fig = plt.figure(figsize=(15.2, 9.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.24)

    # (a) Mean seasonal cycle (2016-2020) vs GLEAM v4.3a
    ax_a = fig.add_subplot(gs[0, 0])
    clim = df_ts.groupby("month")[["GLEAM_mm", "OL_mm", "DA_NoCDF_mm", "DA_CDF_mm"]].mean()
    clim_sd = df_ts.groupby("month")[["GLEAM_mm"]].std()
    months = np.arange(1, 13)
    m_lbls = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

    ax_a.fill_between(months, clim["GLEAM_mm"] - clim_sd["GLEAM_mm"], clim["GLEAM_mm"] + clim_sd["GLEAM_mm"],
                      color="#999999", alpha=0.22, label="GLEAM v4.3a (±1 SD interannual)")
    ax_a.plot(months, clim["GLEAM_mm"], color=OI["black"], lw=2.3, marker="o", ms=5, label="GLEAM v4.3a")
    ax_a.plot(months, clim["OL_mm"], color=OI["blue"], lw=2.0, marker="s", ms=4.8, label="Open-Loop")
    ax_a.plot(months, clim["DA_NoCDF_mm"], color=OI["vermilion"], lw=2.0, ls="--", marker="^", ms=5, label="SMAP DA (raw)")
    ax_a.plot(months, clim["DA_CDF_mm"], color=OI["green"], lw=2.0, ls="-.", marker="D", ms=4.5, label="SMAP DA (CDF-matched)")

    ax_a.set_xticks(months)
    ax_a.set_xticklabels(m_lbls)
    ax_a.set_xlabel("Month")
    ax_a.set_ylabel("Domain-mean ET (mm month$^{-1}$)")
    ax_a.set_title("(a) Mean seasonal ET cycle vs. GLEAM v4.3a (2016–2020)")
    ax_a.grid(True, linestyle="--", alpha=0.45)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)

    # (b) Annual ET bias vs GLEAM v4.3a by year (2016-2020)
    ax_b = fig.add_subplot(gs[0, 1])
    gl_ann = df_et[(df_et["reference"] == "GLEAM_v4.3a") & (df_et["season"] == "Annual") & (df_et["year"] != "2016-2020_mean")]
    yrs = ["2016", "2017", "2018", "2019", "2020"]
    x_y = np.arange(len(yrs))
    w_y = 0.25

    exp_styles = [
        ("OL", "Open-Loop", OI["blue"]),
        ("DA_NoCDF", "SMAP DA (raw)", OI["vermilion"]),
        ("DA_CDF", "SMAP DA (CDF-matched)", OI["green"]),
    ]
    ax_b.axhline(0.0, color="#222222", lw=0.9)
    for idx_e, (ek, lbl, col) in enumerate(exp_styles):
        sub = gl_ann[gl_ann["experiment"] == ek].set_index("year")
        vals = [float(sub.loc[y, "bias_mm"]) for y in yrs]
        bars = ax_b.bar(x_y + (idx_e - 1) * w_y, vals, w_y, color=col, edgecolor="#222222", lw=0.6, label=lbl)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            dy = 2.0 if v >= 0 else -2.5
            ax_b.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.0f}", ha="center", va=va, fontsize=7.5)

    # Add 5-yr RMSE & r summary box
    gl_m = df_et[(df_et["reference"] == "GLEAM_v4.3a") & (df_et["season"] == "Annual") & (df_et["year"] == "2016-2020_mean")].set_index("experiment")
    txt_g = (
        "2016–2020 mean (Bias / RMSE / r):\n"
        f"  Open-Loop: {gl_m.loc['OL','bias_mm']:+.1f} / {gl_m.loc['OL','rmse_mm']:.1f} mm / {gl_m.loc['OL','r_spatial']:.2f}\n"
        f"  DA (raw): {gl_m.loc['DA_NoCDF','bias_mm']:+.1f} / {gl_m.loc['DA_NoCDF','rmse_mm']:.1f} mm / {gl_m.loc['DA_NoCDF','r_spatial']:.2f}\n"
        f"  DA (CDF): {gl_m.loc['DA_CDF','bias_mm']:+.1f} / {gl_m.loc['DA_CDF','rmse_mm']:.1f} mm / {gl_m.loc['DA_CDF','r_spatial']:.2f}"
    )
    ax_b.text(
        0.03, 0.96, txt_g, transform=ax_b.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="#999999", lw=0.6),
    )

    ax_b.set_xticks(x_y)
    ax_b.set_xticklabels(yrs)
    ax_b.set_xlabel("Year")
    ax_b.set_ylabel("Annual ET bias vs. GLEAM v4.3a (mm yr$^{-1}$)")
    ax_b.set_ylim(-15, 155)
    ax_b.set_title("(b) Interannual ET bias vs. GLEAM v4.3a (2016–2020)")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)

    # (c) WaPOR v3 2018-2020 partitioning (E_soil, T_veg, E+T, Total AETI)
    ax_c = fig.add_subplot(gs[1, 0])
    wp_m = df_et[(df_et["reference"] == "WaPOR_v3") & (df_et["year"] == "2018-2020_mean")].copy()
    comps = [
        ("E_soil", "Soil evap.\n(E)"),
        ("T_veg", "Transpiration\n(T)"),
        ("ET_soil_plus_transp", "E + T"),
        ("ET_total_AETI", "Total ET\n(AETI)"),
    ]
    xc = np.arange(len(comps))
    wc = 0.19

    # Plot WaPOR obs bar + 3 model bars
    wp_obs = [float(wp_m[(wp_m["component"] == ck) & (wp_m["experiment"] == "OL")]["obs_mean_mm"].iloc[0]) for ck, _ in comps]
    bars_o = ax_c.bar(xc - 1.5 * wc, wp_obs, wc, color="#4D4D4D", edgecolor="#111111", lw=0.6, label="WaPOR v3")
    for b, v in zip(bars_o, wp_obs):
        ax_c.text(b.get_x() + b.get_width() / 2.0, v + 5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.3)

    for j, (ek, lbl, col) in enumerate(exp_styles):
        vals = [float(wp_m[(wp_m["component"] == ck) & (wp_m["experiment"] == ek)]["sim_mean_mm"].iloc[0]) for ck, _ in comps]
        bars = ax_c.bar(xc + (-0.5 + j) * wc, vals, wc, color=col, edgecolor="#222222", lw=0.6, label=lbl)
        for b, v in zip(bars, vals):
            ax_c.text(b.get_x() + b.get_width() / 2.0, v + 5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.3)

    n_wp = int(wp_m["n_cells"].iloc[0])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([cl for _, cl in comps])
    ax_c.set_ylabel("Mean annual flux (mm yr$^{-1}$)")
    ax_c.set_ylim(0, 490)
    ax_c.set_title(f"(c) ET partitioning vs. FAO WaPOR v3 (2018–2020 mean, n={n_wp:,} cells)")
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_c.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)

    # (d) Annual bias vs WaPOR v3 (2018 wet vs 2019-2020 dry) for E, T, and AETI
    ax_d = fig.add_subplot(gs[1, 1])
    wp_yr = df_et[(df_et["reference"] == "WaPOR_v3") & (df_et["year"].isin(["2018", "2019", "2020"])) & (df_et["component"] == "ET_total_AETI")]
    yrs_w = ["2018", "2019", "2020"]
    xw = np.arange(len(yrs_w))
    ww = 0.24

    ax_d.axhline(0.0, color="#222222", lw=0.9)
    for idx_e, (ek, lbl, col) in enumerate(exp_styles):
        sub = wp_yr[wp_yr["experiment"] == ek].set_index("year")
        vals = [float(sub.loc[y, "bias_mm"]) for y in yrs_w]
        rmses = [float(sub.loc[y, "rmse_mm"]) for y in yrs_w]
        bars = ax_d.bar(xw + (idx_e - 1) * ww, vals, ww, color=col, edgecolor="#222222", lw=0.6, label=lbl)
        for b, v, rm in zip(bars, vals, rmses):
            va = "bottom" if v >= 0 else "top"
            dy = 2.5 if v >= 0 else -3.0
            ax_d.text(b.get_x() + b.get_width() / 2.0, v + dy, f"{v:+.0f}\n({rm:.0f})",
                      ha="center", va=va, fontsize=7.0)

    ax_d.set_xticks(xw)
    ax_d.set_xticklabels(["2018\n(wet)", "2019\n(dry)", "2020\n(dry)"])
    ax_d.set_xlabel("Year")
    ax_d.set_ylabel("Total ET bias vs. WaPOR v3 AETI (mm yr$^{-1}$)")
    ax_d.set_ylim(-102, 165)
    ax_d.set_title("(d) Total ET bias (and RMSE) vs. WaPOR v3 by year")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)

    save_fig(fig, "fig07")


def main():
    print("=" * 80)
    print("SCRIPT 46: Generating Manuscript Figures fig01–fig07 (PDF & PNG, 300 dpi)")
    print("=" * 80)
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07()
    print("[DONE] All 7 manuscript figures generated cleanly.")


if __name__ == "__main__":
    main()
