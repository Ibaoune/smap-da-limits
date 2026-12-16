#!/usr/bin/env python3
"""
Build selection-effect, seasonal drydown, and interannual dry/wet years tables.

Description:
    Generates three manuscript CSV tables from verified 2016-2020 caches and
    upstream outputs of scripts 02, 43, and 44:
      1. manuscript/data/selection_effect.csv: monthly mean (SMAP - OL) for
         all uncensored observations versus QC-accepted observations across all
         7 active soil textures and the full domain.
      2. manuscript/data/drydown_by_texture_season.csv: median drydown timescale
         (tau) and drydown floor (5th percentile p5 and exponential asymptote
         theta_res) for SMAP and OL with 95% spatial-block bootstrap CIs across
         all 7 active soil textures and all 4 seasons + Annual.
      3. manuscript/data/dry_wet_years.csv: annual precipitation, SMAP rejection
         rates (DA-NoCDF and DA-CDF), drydown timescales, and annual water
         budget and assimilation response terms for 2016-2020.
Inputs:
    inputs.lis_input, inputs.soilparm_tbl;
    results/caches/daily_cache_uncensored_2016_2020.npz;
    results/caches/smap_qc_full_audit_2016_2020.csv;
    results/drydown_and_qc/{drydown_events_uncensored_n3.csv, soil_moisture_p5_uncensored.csv};
    manuscript/data/water_budget_2016_2020.csv.
Outputs:
    manuscript/data/selection_effect.csv;
    manuscript/data/drydown_by_texture_season.csv;
    manuscript/data/dry_wet_years.csv.
Usage:
    python scripts/45_build_selection_drydown_interannual_tables.py
Dependencies:
    numpy, pandas, netCDF4; internal module smap_da_limits.paths.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-16    Last modified: 2026-12-16
"""

from __future__ import annotations

import datetime
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO_ROOT = PATHS.repo_root
MANUSCRIPT_DATA_DIR = REPO_ROOT / "manuscript" / "data"
MANUSCRIPT_DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches")
DRYDOWN_DIR = PATHS.out_key("drydown_and_qc")

LIS_INPUT = str(PATHS.input_key("lis_input"))
SOILPARM_PATH = str(PATHS.input_key("soilparm_tbl"))

TEXTURE_NAMES = {
    1: "Sand",
    3: "Sandy Loam",
    4: "Silt Loam",
    6: "Loam",
    7: "Sandy Clay Loam",
    9: "Clay Loam",
    12: "Clay",
}
NOMINAL_CLAY_PCT = {
    1: 3.0,
    3: 10.0,
    4: 13.0,
    6: 19.0,
    7: 27.0,
    9: 34.0,
    12: 58.0,
}
ACTIVE_TEXTURES = [1, 3, 4, 6, 7, 9, 12]


def load_static():
    with nc.Dataset(LIS_INPUT) as ds:
        landmask = np.asarray(ds.variables["LANDMASK"][:]).squeeze() > 0.5
        tex = np.argmax(np.asarray(ds.variables["TEXTURE"][:]), axis=0) + 1
    smcwlt_tbl = {}
    with open(SOILPARM_PATH, "r", encoding="utf-8") as fh:
        in_s = False
        for line in fh:
            if "STAS" in line and "STAS-RUC" not in line:
                in_s = True
                continue
            if "STAS-RUC" in line:
                break
            if in_s and line.strip() and line.strip()[0].isdigit():
                p = [x.strip() for x in line.split(",") if x.strip()]
                if len(p) >= 10:
                    smcwlt_tbl[int(p[0])] = float(p[9])
    smcwlt = np.zeros((121, 181), dtype=np.float32)
    for k, v in smcwlt_tbl.items():
        smcwlt[tex == k] = v
    return landmask, tex, smcwlt


def block_bootstrap_median_ci(values: np.ndarray, block_ids: np.ndarray, n_boot: int = 1000, seed: int = 42):
    v = np.isfinite(values)
    vals = values[v]
    blks = block_ids[v]
    if len(vals) < 5:
        med = float(np.median(vals)) if len(vals) > 0 else np.nan
        return med, np.nan, np.nan
    med = float(np.median(vals))
    uniq_b = np.unique(blks)
    if len(uniq_b) < 2:
        return med, med, med
    # Group values by block for fast resampling
    groups = [vals[blks == b] for b in uniq_b]
    rng = np.random.default_rng(seed)
    n_b = len(groups)
    boot_meds = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        pick = rng.integers(0, n_b, size=n_b)
        sample = np.concatenate([groups[j] for j in pick])
        boot_meds[i] = np.median(sample)
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    return med, float(lo), float(hi)


def build_selection_effect(landmask, tex):
    print("\n>>> [1/3] Building manuscript/data/selection_effect.csv...")
    data = np.load(CACHE_DIR / "daily_cache_uncensored_2016_2020.npz")
    ol_daily = data["ol_daily"]
    smap_cens = data["smap_censored_daily"]
    smap_uncens = data["smap_uncensored_daily"]
    dates = [datetime.date.fromisoformat(str(d)) for d in data["dates_str"]]
    months = np.array([d.month for d in dates])

    groups = [(0, "Domain", landmask)] + [(tid, TEXTURE_NAMES[tid], (tex == tid) & landmask) for tid in ACTIVE_TEXTURES]
    rows = []

    for m in range(1, 13):
        idx_m = np.where(months == m)[0]
        o_u = smap_uncens[idx_m]
        o_c = smap_cens[idx_m]
        f_ol = ol_daily[idx_m]

        valid_u = np.isfinite(o_u) & np.isfinite(f_ol) & (f_ol > 0)
        valid_c = np.isfinite(o_c) & np.isfinite(f_ol) & (f_ol > 0)

        for tid, tname, mask in groups:
            vu = valid_u[:, mask]
            vc = valid_c[:, mask]
            diff_u = (o_u[:, mask] - f_ol[:, mask])[vu]
            diff_c = (o_c[:, mask] - f_ol[:, mask])[vc]
            n_u = int(len(diff_u))
            n_c = int(len(diff_c))
            mu = float(np.mean(diff_u)) if n_u > 0 else np.nan
            mc = float(np.mean(diff_c)) if n_c > 0 else np.nan
            sel = mc - mu if (np.isfinite(mu) and np.isfinite(mc)) else np.nan
            rows.append({
                "month": m,
                "soil_id": tid,
                "texture": tname,
                "n_cells": int(mask.sum()),
                "n_obs_all": n_u,
                "n_obs_accepted": n_c,
                "accepted_pct": round(100.0 * n_c / max(1, n_u), 2) if n_u > 0 else np.nan,
                "mean_all_minus_ol_m3m3": round(mu, 5) if np.isfinite(mu) else np.nan,
                "mean_accepted_minus_ol_m3m3": round(mc, 5) if np.isfinite(mc) else np.nan,
                "selection_effect_m3m3": round(sel, 5) if np.isfinite(sel) else np.nan,
            })

    df = pd.DataFrame(rows)
    out = MANUSCRIPT_DATA_DIR / "selection_effect.csv"
    df.to_csv(out, index=False)
    print(f"[OK] Saved Table B.2: {out} ({df.shape})")
    return df


def build_drydown_table(landmask, tex, smcwlt):
    print("\n>>> [2/3] Building manuscript/data/drydown_by_texture_season.csv (with 95% block-bootstrap CIs)...")
    df_ev = pd.read_csv(DRYDOWN_DIR / "drydown_events_uncensored_n3.csv")
    df_p5 = pd.read_csv(DRYDOWN_DIR / "soil_moisture_p5_uncensored.csv")

    # Compute annual pixel-level p5 from daily cache (for Annual rows)
    data = np.load(CACHE_DIR / "daily_cache_uncensored_2016_2020.npz")
    ol_d = data["ol_daily"]
    sm_u = data["smap_uncensored_daily"]
    rows_l, cols_l = np.where(landmask)
    with np.errstate(all="ignore"):
        p5_ol_ann = np.nanpercentile(ol_d[:, rows_l, cols_l], 5, axis=0)
        p5_sm_ann = np.nanpercentile(sm_u[:, rows_l, cols_l], 5, axis=0)
    # Build pixel block_id lookup from df_p5 (MAM)
    p5_mam = df_p5[df_p5["season"] == "MAM"][["row", "col", "soil_id", "block_id"]].drop_duplicates()
    blk_grid = np.full((121, 181), -1, dtype=int)
    blk_grid[p5_mam["row"].values, p5_mam["col"].values] = p5_mam["block_id"].values
    df_p5_ann = pd.DataFrame({
        "row": rows_l,
        "col": cols_l,
        "soil_id": tex[rows_l, cols_l],
        "block_id": blk_grid[rows_l, cols_l],
        "season": "Annual",
        "p5_ol": p5_ol_ann,
        "p5_smap": p5_sm_ann,
    })
    df_p5_all = pd.concat([df_p5[["row", "col", "soil_id", "block_id", "season", "p5_ol", "p5_smap"]], df_p5_ann], ignore_index=True)

    groups = [(tid, TEXTURE_NAMES[tid], (tex == tid) & landmask, NOMINAL_CLAY_PCT[tid]) for tid in ACTIVE_TEXTURES]
    groups.append((0, "Domain", landmask, np.nan))

    out_rows = []
    for s_name in ["DJF", "MAM", "JJA", "SON", "Annual"]:
        ev_s = df_ev if s_name == "Annual" else df_ev[df_ev["season"] == s_name]
        p5_s = df_p5_all[df_p5_all["season"] == s_name]

        for tid, tname, tmask, clay_pct in groups:
            n_cells = int(tmask.sum())
            wlt_val = float(np.mean(smcwlt[tmask]))
            ev_g = ev_s if tid == 0 else ev_s[ev_s["soil_id"] == tid]
            p5_g = p5_s if tid == 0 else p5_s[p5_s["soil_id"] == tid]

            n_ev = len(ev_g)
            ts_med, ts_lo, ts_hi = block_bootstrap_median_ci(ev_g["tau_smap"].values, ev_g["block_id"].values, n_boot=1000, seed=42)
            to_med, to_lo, to_hi = block_bootstrap_median_ci(ev_g["tau_ol"].values, ev_g["block_id"].values, n_boot=1000, seed=43)
            ratio = to_med / ts_med if (np.isfinite(ts_med) and ts_med > 0 and np.isfinite(to_med)) else np.nan

            # Drydown floor: empirical 5th percentile (p5) AND fitted exponential asymptote (theta_res)
            ps_med, ps_lo, ps_hi = block_bootstrap_median_ci(p5_g["p5_smap"].values, p5_g["block_id"].values, n_boot=1000, seed=44)
            po_med, po_lo, po_hi = block_bootstrap_median_ci(p5_g["p5_ol"].values, p5_g["block_id"].values, n_boot=1000, seed=45)

            rs_med, rs_lo, rs_hi = block_bootstrap_median_ci(ev_g["theta_res_smap"].values, ev_g["block_id"].values, n_boot=1000, seed=46)
            ro_med, ro_lo, ro_hi = block_bootstrap_median_ci(ev_g["theta_res_ol"].values, ev_g["block_id"].values, n_boot=1000, seed=47)

            def rnd(x, d=3):
                return round(float(x), d) if np.isfinite(x) else np.nan

            out_rows.append({
                "season": s_name,
                "soil_id": tid,
                "texture": tname,
                "n_cells": n_cells,
                "clay_pct": round(clay_pct, 1) if np.isfinite(clay_pct) else np.nan,
                "smcwlt_m3m3": round(wlt_val, 4),
                "n_events": n_ev,
                "tau_smap_median_d": rnd(ts_med, 2),
                "tau_smap_ci95_low_d": rnd(ts_lo, 2),
                "tau_smap_ci95_high_d": rnd(ts_hi, 2),
                "tau_ol_median_d": rnd(to_med, 2),
                "tau_ol_ci95_low_d": rnd(to_lo, 2),
                "tau_ol_ci95_high_d": rnd(to_hi, 2),
                "tau_ratio_ol_over_smap": rnd(ratio, 2),
                "floor_p5_smap_median_m3m3": rnd(ps_med, 4),
                "floor_p5_smap_ci95_low_m3m3": rnd(ps_lo, 4),
                "floor_p5_smap_ci95_high_m3m3": rnd(ps_hi, 4),
                "floor_p5_ol_median_m3m3": rnd(po_med, 4),
                "floor_p5_ol_ci95_low_m3m3": rnd(po_lo, 4),
                "floor_p5_ol_ci95_high_m3m3": rnd(po_hi, 4),
                "theta_res_smap_median_m3m3": rnd(rs_med, 4),
                "theta_res_smap_ci95_low_m3m3": rnd(rs_lo, 4),
                "theta_res_smap_ci95_high_m3m3": rnd(rs_hi, 4),
                "theta_res_ol_median_m3m3": rnd(ro_med, 4),
                "theta_res_ol_ci95_low_m3m3": rnd(ro_lo, 4),
                "theta_res_ol_ci95_high_m3m3": rnd(ro_hi, 4),
            })

    df_out = pd.DataFrame(out_rows)
    out = MANUSCRIPT_DATA_DIR / "drydown_by_texture_season.csv"
    df_out.to_csv(out, index=False)
    print(f"[OK] Saved Table B.3: {out} ({df_out.shape})")
    return df_ev, df_out


def build_dry_wet_years(df_ev):
    print("\n>>> [3/3] Building manuscript/data/dry_wet_years.csv...")
    df_wb = pd.read_csv(MANUSCRIPT_DATA_DIR / "water_budget_2016_2020.csv")
    df_qc = pd.read_csv(CACHE_DIR / "smap_qc_full_audit_2016_2020.csv")

    df_ev = df_ev.copy()
    df_ev["year"] = df_ev["start_date"].astype(str).str.slice(0, 4).astype(int)

    rows = []
    for yr in [2016, 2017, 2018, 2019, 2020]:
        yr_s = str(yr)
        wb_ann = df_wb[(df_wb["year"] == yr_s) & (df_wb["season"] == "Annual")].set_index("experiment")
        qc_yr = df_qc[df_qc["year"].astype(str) == yr_s].set_index("experiment")

        ev_y = df_ev[df_ev["year"] == yr]
        ev_mam = ev_y[ev_y["season"] == "MAM"]

        ol = wb_ann.loc["OL"]
        nc_wb = wb_ann.loc["DA_NoCDF"]
        cf_wb = wb_ann.loc["DA_CDF"]
        nc_qc = qc_yr.loc["DA_NoCDF"]
        cf_qc = qc_yr.loc["DA_CDF"]

        tau_smap_mam = float(np.median(ev_mam["tau_smap"])) if len(ev_mam) > 0 else np.nan
        tau_ol_mam = float(np.median(ev_mam["tau_ol"])) if len(ev_mam) > 0 else np.nan
        tau_smap_ann = float(np.median(ev_y["tau_smap"])) if len(ev_y) > 0 else np.nan
        tau_ol_ann = float(np.median(ev_y["tau_ol"])) if len(ev_y) > 0 else np.nan

        rows.append({
            "year": yr_s,
            "P_annual_mm": round(float(ol["P_mm"]), 2),
            "wilt_rejection_nocdf_pct": round(float(nc_qc["wilt_rej_pct_of_r1"]), 2),
            "total_rejection_nocdf_pct": round(float(nc_qc["total_model_and_cdf_rej_pct_of_r1"]), 2),
            "wilt_rejection_cdf_pct": round(float(cf_qc["wilt_rej_pct_of_r1"]), 2),
            "cdf_scaling_rejection_cdf_pct": round(float(cf_qc["cdf_rej_pct_of_r1"]), 2),
            "total_rejection_cdf_pct": round(float(cf_qc["total_model_and_cdf_rej_pct_of_r1"]), 2),
            "n_drydown_events_mam": int(len(ev_mam)),
            "tau_smap_mam_median_d": round(tau_smap_mam, 2),
            "tau_ol_mam_median_d": round(tau_ol_mam, 2),
            "tau_ratio_mam": round(tau_ol_mam / tau_smap_mam, 2),
            "n_drydown_events_annual": int(len(ev_y)),
            "tau_smap_annual_median_d": round(tau_smap_ann, 2),
            "tau_ol_annual_median_d": round(tau_ol_ann, 2),
            "ET_OL_mm": round(float(ol["ET_mm"]), 2),
            "Qs_OL_mm": round(float(ol["Qs_mm"]), 2),
            "Qsb_OL_mm": round(float(ol["Qsb_mm"]), 2),
            "dStock_OL_mm": round(float(ol["dStock_mm"]), 2),
            "ET_DA_NoCDF_mm": round(float(nc_wb["ET_mm"]), 2),
            "dET_DA_NoCDF_mm": round(float(nc_wb["dET_vs_OL_mm"]), 2),
            "dQs_DA_NoCDF_mm": round(float(nc_wb["dQs_vs_OL_mm"]), 2),
            "dQsb_DA_NoCDF_mm": round(float(nc_wb["dQsb_vs_OL_mm"]), 2),
            "dStock_DA_NoCDF_mm": round(float(nc_wb["dStock_vs_OL_mm"]), 2),
            "Incr_Col_DA_NoCDF_mm": round(float(nc_wb["Incr_Col_mm"]), 2),
            "Response_DA_NoCDF_mm": round(float(nc_wb["Response_mm"]), 2),
            "Gap_DA_NoCDF_mm": round(float(nc_wb["Gap_Response_minus_Incr_mm"]), 2),
            "ET_DA_CDF_mm": round(float(cf_wb["ET_mm"]), 2),
            "dET_DA_CDF_mm": round(float(cf_wb["dET_vs_OL_mm"]), 2),
            "dQs_DA_CDF_mm": round(float(cf_wb["dQs_vs_OL_mm"]), 2),
            "dQsb_DA_CDF_mm": round(float(cf_wb["dQsb_vs_OL_mm"]), 2),
            "dStock_DA_CDF_mm": round(float(cf_wb["dStock_vs_OL_mm"]), 2),
            "Incr_Col_DA_CDF_mm": round(float(cf_wb["Incr_Col_mm"]), 2),
            "Response_DA_CDF_mm": round(float(cf_wb["Response_mm"]), 2),
            "Gap_DA_CDF_mm": round(float(cf_wb["Gap_Response_minus_Incr_mm"]), 2),
        })

    df_out = pd.DataFrame(rows)
    # Add 5-year mean row
    mean_row = {"year": "2016-2020_mean"}
    for c in df_out.columns:
        if c == "year":
            continue
        if c.startswith("n_drydown"):
            mean_row[c] = int(round(df_out[c].mean()))
        else:
            mean_row[c] = round(float(df_out[c].mean()), 2)
    df_out = pd.concat([df_out, pd.DataFrame([mean_row])], ignore_index=True)

    out = MANUSCRIPT_DATA_DIR / "dry_wet_years.csv"
    df_out.to_csv(out, index=False)
    print(f"[OK] Saved Table B.7: {out} ({df_out.shape})")
    return df_out


def main():
    t0 = time.time()
    print("=" * 80)
    print("SCRIPT 45: Selection Effect, Seasonal Drydown, and Interannual Summary Tables")
    print("=" * 80)
    landmask, tex, smcwlt = load_static()
    build_selection_effect(landmask, tex)
    df_ev, _ = build_drydown_table(landmask, tex, smcwlt)
    build_dry_wet_years(df_ev)
    print(f"\n[DONE] Completed in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
