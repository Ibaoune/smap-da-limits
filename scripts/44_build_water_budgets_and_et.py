#!/usr/bin/env python3
"""
Build 2016-2020 and 2018 domain water budgets and multi-year ET evaluation tables.

Description:
    Computes exact monthly, seasonal (DJF, MAM, JJA, SON), and annual domain
    water budgets directly from Noah-MP 4.0.1 LIS_HIST fluxes, monthly LIS_RST
    restarts (separating soil column, snowpack, aquifer, and canopy storages),
    and archived 4-layer EnKF analysis increments:
      1. 2016-2020 production runs (OL, DA_NoCDF, DA_CDF) ->
         manuscript/data/water_budget_2016_2020.csv
      2. 2018 mechanistic ablation runs (OL_DAIC, ENS_OPL, ENS_corr, DA_nocdf,
         DA_nocdf_nowilt, DA_corr) on their verified common intersection mask ->
         manuscript/data/water_budget_2018_domain.csv
      3. ET evaluation of OL, DA_NoCDF, and DA_CDF against GLEAM v4.3a
         (2016-2020, annual and seasonal) and FAO WaPOR v3 (2018-2020, annual
         total AETI, soil evaporation E, transpiration T, and E+T) ->
         manuscript/data/et_evaluation.csv
    Also caches 2016-2020 mean annual precipitation, elevation, and texture grids
    for Figure 1 and monthly ET time series for Figure 7.
Inputs:
    inputs.lis_input, inputs.opl_2016_2020, inputs.da_nocdf_2016_2020,
    inputs.da_cdf_2016_2020, inputs.spinup_opl, inputs.spinup_da,
    inputs.sensitivity_2018_root, inputs.gleam_dir, inputs.wapor_aeti_dir,
    inputs.wapor_e_dir, inputs.wapor_t_dir via configs/paths.yaml.
Outputs:
    manuscript/data/water_budget_2016_2020.csv;
    manuscript/data/water_budget_2018_domain.csv;
    manuscript/data/et_evaluation.csv;
    results/caches/domain_climatology_2016_2020.npz;
    results/caches/et_monthly_series_2016_2020.csv;
    results/caches/water_budget_2016_2020_monthly.csv.
Usage:
    python scripts/44_build_water_budgets_and_et.py
Dependencies:
    numpy, pandas, netCDF4, tifffile; internal module smap_da_limits.paths.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-16    Last modified: 2026-12-16
"""

from __future__ import annotations

import datetime
import glob
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO_ROOT = PATHS.repo_root
MANUSCRIPT_DATA_DIR = REPO_ROOT / "manuscript" / "data"
MANUSCRIPT_DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches", mkdir=True)

LIS_INPUT = str(PATHS.input_key("lis_input"))
OPL_DIR = str(PATHS.input_key("opl_2016_2020"))
DA_NOCDF_DIR = str(PATHS.input_key("da_nocdf_2016_2020"))
DA_CDF_DIR = str(PATHS.input_key("da_cdf_2016_2020"))
SPINUP_OPL_DIR = str(PATHS.input_key("spinup_opl"))
SPINUP_DA_DIR = str(PATHS.input_key("spinup_da"))
SENS_2018_DIR = str(PATHS.input_key("sensitivity_2018_root"))
GLEAM_DIR = str(PATHS.input_key("gleam_dir"))
WAPOR_AETI_DIR = str(PATHS.input_key("wapor_aeti_dir"))
WAPOR_E_DIR = str(PATHS.input_key("wapor_e_dir"))
WAPOR_T_DIR = str(PATHS.input_key("wapor_t_dir"))

DZ_M = np.array([0.1, 0.3, 0.6, 1.0], dtype=np.float64)
DZ_MM = DZ_M * 1000.0
YEARS = [2016, 2017, 2018, 2019, 2020]
SEASONS_ORDER = ["DJF", "MAM", "JJA", "SON", "Annual"]
SEASON_MONTHS = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
    "Annual": list(range(1, 13)),
}


def load_static():
    with nc.Dataset(LIS_INPUT) as ds:
        landmask = np.asarray(ds.variables["LANDMASK"][:]).squeeze() > 0.5
        tex = np.argmax(np.asarray(ds.variables["TEXTURE"][:]), axis=0) + 1
        elev = np.asarray(ds.variables["ELEVATION"][:]).squeeze().astype(np.float32)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    return landmask, tex, elev, lat, lon


def read_restart_components(fp: str, n_tiles: int = 16030) -> dict[str, np.ndarray]:
    """Return tile-level ensemble-mean storage components in mm (shape n_tiles,)."""
    with nc.Dataset(fp) as ds:
        smc = np.asarray(ds.variables["SMC"][:], dtype=np.float64)
        wa = np.asarray(ds.variables["WA"][:], dtype=np.float64)
        can = np.asarray(ds.variables["CANWAT"][:], dtype=np.float64)
        sneqv = np.asarray(ds.variables["SNEQV"][:], dtype=np.float64)

    if smc.ndim == 3:
        smc_m = np.mean(smc, axis=2)
        wa_m = np.mean(wa, axis=1)
        can_m = np.mean(can, axis=1)
        sn_m = np.mean(sneqv, axis=1)
    elif smc.ndim == 2 and smc.shape[1] == n_tiles * 20:
        smc_m = np.mean(smc.reshape(4, n_tiles, 20), axis=2)
        wa_m = np.mean(wa.reshape(n_tiles, 20), axis=1)
        can_m = np.mean(can.reshape(n_tiles, 20), axis=1)
        sn_m = np.mean(sneqv.reshape(n_tiles, 20), axis=1)
    else:
        smc_m = smc.reshape(4, n_tiles)
        wa_m = wa.reshape(n_tiles)
        can_m = can.reshape(n_tiles)
        sn_m = sneqv.reshape(n_tiles)

    soil_mm = np.sum(smc_m * DZ_MM[:, None], axis=0)
    total_mm = soil_mm + sn_m + wa_m + can_m
    return {
        "soil": soil_mm,
        "snow": sn_m,
        "aquifer": wa_m,
        "canopy": can_m,
        "total": total_mm,
    }


def find_2016_2020_restart(exp_name: str, year: int, month: int) -> str:
    """Find restart at start of (year, month) i.e. YYYY-MM-01 00:00."""
    if year == 2016 and month == 1:
        if exp_name == "OL":
            return os.path.join(SPINUP_OPL_DIR, "restarts", "LIS_RST_NOAHMP401_201601010000.d01.nc")
        return os.path.join(SPINUP_DA_DIR, "restarts", "surf", "LIS_RST_NOAHMP401_201601010000.d01.nc")

    base = {"OL": OPL_DIR, "DA_NoCDF": DA_NOCDF_DIR, "DA_CDF": DA_CDF_DIR}[exp_name]
    ym_tag = f"{year:04d}{month:02d}010000"
    # Previous month folder in output/
    prev_y, prev_m = (year - 1, 12) if month == 1 else (year, month - 1)
    cands = [
        os.path.join(base, "restarts", "surf", f"LIS_RST_NOAHMP401_{ym_tag}.d01.nc"),
        os.path.join(base, "restarts", f"LIS_RST_NOAHMP401_{ym_tag}.d01.nc"),
        os.path.join(base, "output", f"{prev_y:04d}-{prev_m:02d}", "SURFACEMODEL", f"{year:04d}{month:02d}", f"LIS_RST_NOAHMP401_{ym_tag}.d01.nc"),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"Missing restart for {exp_name} {year}-{month:02d}: tried {cands}")


def process_multiyear_month(args):
    """Extract monthly 2D fluxes and EnKF increments for one (exp, year, month)."""
    exp_name, year, month, landmask = args
    base = {"OL": OPL_DIR, "DA_NoCDF": DA_NOCDF_DIR, "DA_CDF": DA_CDF_DIR}[exp_name]
    ym_dash = f"{year:04d}-{month:02d}"
    ym_comp = f"{year:04d}{month:02d}"

    hist_files = sorted(glob.glob(os.path.join(base, "output", ym_dash, "SURFACEMODEL", "*", "LIS_HIST_*.d01.nc")))
    if not hist_files:
        raise FileNotFoundError(f"No LIS_HIST files for {exp_name} {ym_dash}")

    p_2d = np.zeros((121, 181), dtype=np.float64)
    et_2d = np.zeros((121, 181), dtype=np.float64)
    esoil_2d = np.zeros((121, 181), dtype=np.float64)
    tveg_2d = np.zeros((121, 181), dtype=np.float64)
    ecan_2d = np.zeros((121, 181), dtype=np.float64)
    qs_2d = np.zeros((121, 181), dtype=np.float64)
    qsb_2d = np.zeros((121, 181), dtype=np.float64)

    for fp in hist_files:
        with nc.Dataset(fp) as ds:
            p_2d += np.asarray(ds.variables["TotalPrecip_tavg"][:]).squeeze() * 86400.0
            et_2d += np.asarray(ds.variables["Evap_tavg"][:]).squeeze() * 86400.0
            esoil_2d += np.asarray(ds.variables["ESoil_tavg"][:]).squeeze() * 86400.0
            tveg_2d += np.asarray(ds.variables["TVeg_tavg"][:]).squeeze() * 86400.0
            ecan_2d += np.asarray(ds.variables["ECanop_tavg"][:]).squeeze() * 86400.0
            qs_2d += np.asarray(ds.variables["Qs_tavg"][:]).squeeze() * 86400.0
            qsb_2d += np.asarray(ds.variables["Qsb_tavg"][:]).squeeze() * 86400.0

    inc_l = [0.0, 0.0, 0.0, 0.0]
    if exp_name != "OL":
        inc_files = sorted(glob.glob(os.path.join(base, "output", ym_dash, "EnKF", ym_comp, "*_incr*.nc")))
        inc_files = [f for f in inc_files if not f.endswith(".tmp")]
        for fp in inc_files:
            with nc.Dataset(fp) as ds:
                for l in range(4):
                    vname = f"anlys_incr_Soil Moisture Layer {l+1}_01"
                    arr = np.asarray(ds.variables[vname][:]).squeeze()
                    v = np.isfinite(arr) & (arr > -100.0) & (arr < 100.0) & landmask
                    if np.any(v):
                        # Mean over all landmask cells (zeros where no update occurred)
                        inc_l[l] += float(np.sum(arr[v]) / landmask.sum()) * DZ_MM[l]

    # Restarts at start and end of month
    next_y, next_m = (year + 1, 1) if month == 12 else (year, month + 1)
    rst_s = read_restart_components(find_2016_2020_restart(exp_name, year, month))
    rst_e = read_restart_components(find_2016_2020_restart(exp_name, next_y, next_m))

    rec = {
        "experiment": exp_name,
        "year": year,
        "month": month,
        "n_days": len(hist_files),
        "P_mm": float(np.mean(p_2d[landmask])),
        "ET_mm": float(np.mean(et_2d[landmask])),
        "ESoil_mm": float(np.mean(esoil_2d[landmask])),
        "TVeg_mm": float(np.mean(tveg_2d[landmask])),
        "ECanop_mm": float(np.mean(ecan_2d[landmask])),
        "Qs_mm": float(np.mean(qs_2d[landmask])),
        "Qsb_mm": float(np.mean(qsb_2d[landmask])),
        "dSoil_mm": float(np.mean(rst_e["soil"] - rst_s["soil"])),
        "dSnow_mm": float(np.mean(rst_e["snow"] - rst_s["snow"])),
        "dAquifer_mm": float(np.mean(rst_e["aquifer"] - rst_s["aquifer"])),
        "dCanopy_mm": float(np.mean(rst_e["canopy"] - rst_s["canopy"])),
        "dStock_mm": float(np.mean(rst_e["total"] - rst_s["total"])),
        "Incr_L1_mm": inc_l[0],
        "Incr_L2_mm": inc_l[1],
        "Incr_L3_mm": inc_l[2],
        "Incr_L4_mm": inc_l[3],
        "Incr_Col_mm": sum(inc_l),
    }

    return rec, p_2d.astype(np.float32), et_2d.astype(np.float32), esoil_2d.astype(np.float32), tveg_2d.astype(np.float32)


def build_2016_2020_water_budget_and_grids(landmask):
    print("\n>>> [1/3] Computing 2016-2020 monthly/seasonal/annual water budgets & 2D ET/P grids...")
    tasks = [
        (exp, yr, m, landmask)
        for exp in ("OL", "DA_NoCDF", "DA_CDF")
        for yr in YEARS
        for m in range(1, 13)
    ]
    with mp.Pool(processes=16) as pool:
        out_list = pool.map(process_multiyear_month, tasks)

    recs = []
    # Keep 2D grids for ET evaluation and Fig 1 P climatology
    # Dict[(exp, year, month)] -> 2D float32
    et_grids = {}
    esoil_grids = {}
    tveg_grids = {}
    p_ol_grids = {}

    for rec, p_2d, et_2d, es_2d, tv_2d in out_list:
        recs.append(rec)
        key = (rec["experiment"], rec["year"], rec["month"])
        et_grids[key] = et_2d
        esoil_grids[key] = es_2d
        tveg_grids[key] = tv_2d
        if rec["experiment"] == "OL":
            p_ol_grids[(rec["year"], rec["month"])] = p_2d

    df_m = pd.DataFrame(recs).sort_values(["experiment", "year", "month"]).reset_index(drop=True)
    df_m["WB_Residual_mm"] = df_m["P_mm"] - df_m["ET_mm"] - df_m["Qs_mm"] - df_m["Qsb_mm"] - df_m["dStock_mm"]
    df_m.to_csv(CACHE_DIR / "water_budget_2016_2020_monthly.csv", index=False)

    # Aggregate to (year, season) + 2016-2020_mean
    sum_cols = [
        "P_mm", "ET_mm", "ESoil_mm", "TVeg_mm", "ECanop_mm", "Qs_mm", "Qsb_mm",
        "dSoil_mm", "dSnow_mm", "dAquifer_mm", "dCanopy_mm", "dStock_mm",
        "Incr_L1_mm", "Incr_L2_mm", "Incr_L3_mm", "Incr_L4_mm", "Incr_Col_mm",
    ]
    agg_rows = []
    for yr in YEARS:
        for s_name in SEASONS_ORDER:
            mlist = SEASON_MONTHS[s_name]
            sub_y = df_m[(df_m["year"] == yr) & (df_m["month"].isin(mlist))]
            ol_s = sub_y[sub_y["experiment"] == "OL"][sum_cols].sum()
            for exp in ("OL", "DA_NoCDF", "DA_CDF"):
                ex_s = sub_y[sub_y["experiment"] == exp][sum_cols].sum()
                wb_res = float(ex_s["P_mm"] - ex_s["ET_mm"] - ex_s["Qs_mm"] - ex_s["Qsb_mm"] - ex_s["dStock_mm"])
                dP = float(ex_s["P_mm"] - ol_s["P_mm"])
                dET = float(ex_s["ET_mm"] - ol_s["ET_mm"])
                dQs = float(ex_s["Qs_mm"] - ol_s["Qs_mm"])
                dQsb = float(ex_s["Qsb_mm"] - ol_s["Qsb_mm"])
                dStock = float(ex_s["dStock_mm"] - ol_s["dStock_mm"])
                resp = dET + dQs + dQsb + dStock - dP
                gap = resp - float(ex_s["Incr_Col_mm"]) if exp != "OL" else 0.0

                row = {"year": str(yr), "season": s_name, "experiment": exp, "n_cells": int(landmask.sum())}
                for c in sum_cols:
                    row[c] = round(float(ex_s[c]), 4)
                row["WB_Residual_mm"] = round(wb_res, 4)
                row["dP_vs_OL_mm"] = round(dP, 4)
                row["dET_vs_OL_mm"] = round(dET, 4)
                row["dQs_vs_OL_mm"] = round(dQs, 4)
                row["dQsb_vs_OL_mm"] = round(dQsb, 4)
                row["dStock_vs_OL_mm"] = round(dStock, 4)
                row["Response_mm"] = round(resp, 4)
                row["Gap_Response_minus_Incr_mm"] = round(gap, 4)
                agg_rows.append(row)

    df_b4 = pd.DataFrame(agg_rows)

    # Add 5-year mean rows ("2016-2020_mean")
    mean_rows = []
    num_cols = [c for c in df_b4.columns if c not in ("year", "season", "experiment", "n_cells")]
    for s_name in SEASONS_ORDER:
        for exp in ("OL", "DA_NoCDF", "DA_CDF"):
            sub = df_b4[(df_b4["season"] == s_name) & (df_b4["experiment"] == exp)]
            mr = {"year": "2016-2020_mean", "season": s_name, "experiment": exp, "n_cells": int(landmask.sum())}
            for c in num_cols:
                mr[c] = round(float(sub[c].mean()), 4)
            mean_rows.append(mr)
    df_b4 = pd.concat([df_b4, pd.DataFrame(mean_rows)], ignore_index=True)

    out_b4 = MANUSCRIPT_DATA_DIR / "water_budget_2016_2020.csv"
    df_b4.to_csv(out_b4, index=False)
    print(f"[OK] Saved Table B.4: {out_b4} ({df_b4.shape})")

    # Cross-check against A6_annual_budget.csv
    a6_path = PATHS.out_key("interannual") / "A6_annual_budget.csv"
    if a6_path.exists():
        df_a6 = pd.read_csv(a6_path)
        df_a6 = df_a6[df_a6["region"] == "Domaine complet"]
        map_run = {"OPL": "OL", "DA_nocdf": "DA_NoCDF", "DA_cdf": "DA_CDF"}
        max_d = 0.0
        for _, r in df_a6.iterrows():
            sub = df_b4[(df_b4["year"] == str(int(r["year"]))) & (df_b4["season"] == "Annual") & (df_b4["experiment"] == map_run[r["run"]])]
            if len(sub) == 1:
                for col_a6, col_b4 in [("P_mm", "P_mm"), ("ET_mm", "ET_mm"), ("Qs_mm", "Qs_mm"), ("Qsb_mm", "Qsb_mm"), ("Delta_S_total_mm", "dStock_mm")]:
                    max_d = max(max_d, abs(float(r[col_a6]) - float(sub.iloc[0][col_b4])))
        print(f"  [CROSS-CHECK vs A6_annual_budget.csv] Max abs diff across P/ET/Qs/Qsb/dStock: {max_d:.4f} mm")

    return df_b4, et_grids, esoil_grids, tveg_grids, p_ol_grids


def build_2018_domain_water_budget(landmask):
    print("\n>>> [2/3] Computing 2018 domain water budget across 6 runs on common intersection mask...")
    exp_cfgs = {
        "OL_DAIC": {
            "dir": os.path.join(SENS_2018_DIR, "OL_DAIC_2018"),
            "is_da": False,
            "style": "flat",
            "init_rst": os.path.join(SENS_2018_DIR, "OL_DAIC_2018", "restart", "LIS_RST_NOAHMP401_201801010000.d01.nc"),
        },
        "ENS_OPL": {
            "dir": os.path.join(SENS_2018_DIR, "ENS_OPL_2018"),
            "is_da": False,
            "style": "flat",
            "init_rst": os.path.join(DA_NOCDF_DIR, "restarts", "surf", "LIS_RST_NOAHMP401_201801010000.d01.nc"),
        },
        "ENS_corr": {
            "dir": os.path.join(SENS_2018_DIR, "ENS_corr_2018"),
            "is_da": False,
            "style": "flat",
            "init_rst": os.path.join(DA_NOCDF_DIR, "restarts", "surf", "LIS_RST_NOAHMP401_201801010000.d01.nc"),
        },
        "DA_nocdf": {
            "dir": DA_NOCDF_DIR,
            "is_da": True,
            "style": "hierarchical",
            "init_rst": os.path.join(DA_NOCDF_DIR, "restarts", "surf", "LIS_RST_NOAHMP401_201801010000.d01.nc"),
        },
        "DA_nocdf_nowilt": {
            "dir": os.path.join(SENS_2018_DIR, "DA_nocdf_nowilt_2018"),
            "is_da": True,
            "style": "flat",
            "init_rst": os.path.join(DA_NOCDF_DIR, "restarts", "surf", "LIS_RST_NOAHMP401_201801010000.d01.nc"),
        },
        "DA_corr": {
            "dir": os.path.join(SENS_2018_DIR, "DA_corr_2018"),
            "is_da": True,
            "style": "flat",
            "init_rst": os.path.join(DA_NOCDF_DIR, "restarts", "surf", "LIS_RST_NOAHMP401_201801010000.d01.nc"),
        },
    }

    # Verify OL_DAIC initial restart == ensemble mean of DA_nocdf 2018-01-01 restart
    r_old = read_restart_components(exp_cfgs["OL_DAIC"]["init_rst"])
    r_ens = read_restart_components(exp_cfgs["DA_nocdf"]["init_rst"])
    for comp in ("soil", "snow", "aquifer", "canopy", "total"):
        diff_ic = float(np.max(np.abs(r_old[comp] - r_ens[comp])))
        mean_ic = float(np.mean(r_old[comp] - r_ens[comp]))
        print(f"  [IC CHECK OL_DAIC vs DA_nocdf 2018-01-01] {comp}: mean_diff={mean_ic:.6f} mm, max_abs_diff={diff_ic:.6f} mm")

    # Verify common valid mask across all 6 experiments on 121x181 grid
    common_mask = landmask.copy()
    for exp, cfg in exp_cfgs.items():
        # Check Jan 2 and Jul 2 LIS_HIST
        if cfg["style"] == "hierarchical":
            sample_fps = [
                os.path.join(cfg["dir"], "output/2018-01/SURFACEMODEL/201801/LIS_HIST_201801020000.d01.nc"),
                os.path.join(cfg["dir"], "output/2018-07/SURFACEMODEL/201807/LIS_HIST_201807020000.d01.nc"),
            ]
        else:
            sample_fps = [
                os.path.join(cfg["dir"], "output/SURFACEMODEL/201801/LIS_HIST_201801020000.d01.nc"),
                os.path.join(cfg["dir"], "output/SURFACEMODEL/201807/LIS_HIST_201807020000.d01.nc"),
            ]
        for sfp in sample_fps:
            with nc.Dataset(sfp) as ds:
                for vn in ("Evap_tavg", "Qs_tavg", "Qsb_tavg"):
                    arr = np.asarray(ds.variables[vn][:]).squeeze()
                    common_mask &= np.isfinite(arr) & (arr > -9000.0)
    n_common = int(common_mask.sum())
    print(f"  [COMMON MASK] Intersection across all 6 2018 runs: {n_common} / {int(landmask.sum())} land cells")
    # Tile indices within the 16,030 land tiles corresponding to common_mask
    tile_sel = common_mask[landmask]

    # Unperturbed 2018 monthly P from OPL for OL_DAIC
    opl_p_2018 = {}
    for m in range(1, 13):
        fps = sorted(glob.glob(os.path.join(OPL_DIR, f"output/2018-{m:02d}/SURFACEMODEL/*/LIS_HIST_*.d01.nc")))
        psum = 0.0
        for fp in fps:
            with nc.Dataset(fp) as ds:
                psum += float(np.mean(np.asarray(ds.variables["TotalPrecip_tavg"][:]).squeeze()[common_mask] * 86400.0))
        opl_p_2018[m] = psum

    # Read 13 monthly restarts per experiment
    exp_rsts = {}
    for exp, cfg in exp_cfgs.items():
        rlist = [read_restart_components(cfg["init_rst"])]
        for m in range(1, 13):
            ym = f"2018{m:02d}"
            if cfg["style"] == "hierarchical":
                patt = os.path.join(cfg["dir"], f"output/2018-{m:02d}/SURFACEMODEL/*/LIS_RST_NOAHMP401_*.d01.nc")
            else:
                patt = os.path.join(cfg["dir"], f"output/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.d01.nc")
                if m == 12:
                    patt = os.path.join(cfg["dir"], "output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_*.d01.nc")
            rfiles = sorted(glob.glob(patt))
            if not rfiles:
                raise FileNotFoundError(f"Missing 2018 restart for {exp} m={m}: {patt}")
            rlist.append(read_restart_components(rfiles[-1]))
        exp_rsts[exp] = rlist

    # Extract monthly fluxes and increments
    monthly_rows = []
    for exp, cfg in exp_cfgs.items():
        for m in range(1, 13):
            if cfg["style"] == "hierarchical":
                hfiles = sorted(glob.glob(os.path.join(cfg["dir"], f"output/2018-{m:02d}/SURFACEMODEL/*/LIS_HIST_*.d01.nc")))
                inc_patt = os.path.join(cfg["dir"], f"output/2018-{m:02d}/EnKF/2018{m:02d}/*_incr*.nc")
            else:
                d_start = datetime.date(2018, m, 1)
                d_next = datetime.date(2019, 1, 1) if m == 12 else datetime.date(2018, m + 1, 1)
                hfiles = []
                for k in range((d_next - d_start).days):
                    dh = d_start + datetime.timedelta(days=k + 1)
                    hfiles.append(os.path.join(cfg["dir"], f"output/SURFACEMODEL/{dh.strftime('%Y%m')}/LIS_HIST_{dh.strftime('%Y%m%d')}0000.d01.nc"))
                inc_patt = os.path.join(cfg["dir"], f"output/EnKF/2018{m:02d}/*_incr*.nc")

            p_v = et_v = es_v = tv_v = ec_v = qs_v = qsb_v = 0.0
            for fp in hfiles:
                with nc.Dataset(fp) as ds:
                    if "TotalPrecip_tavg" in ds.variables:
                        p_v += float(np.mean(np.asarray(ds.variables["TotalPrecip_tavg"][:]).squeeze()[common_mask] * 86400.0))
                    et_v += float(np.mean(np.asarray(ds.variables["Evap_tavg"][:]).squeeze()[common_mask] * 86400.0))
                    es_v += float(np.mean(np.asarray(ds.variables["ESoil_tavg"][:]).squeeze()[common_mask] * 86400.0))
                    tv_v += float(np.mean(np.asarray(ds.variables["TVeg_tavg"][:]).squeeze()[common_mask] * 86400.0))
                    ec_v += float(np.mean(np.asarray(ds.variables["ECanop_tavg"][:]).squeeze()[common_mask] * 86400.0))
                    qs_v += float(np.mean(np.asarray(ds.variables["Qs_tavg"][:]).squeeze()[common_mask] * 86400.0))
                    qsb_v += float(np.mean(np.asarray(ds.variables["Qsb_tavg"][:]).squeeze()[common_mask] * 86400.0))
            if exp == "OL_DAIC":
                p_v = opl_p_2018[m]

            inc_l = [0.0, 0.0, 0.0, 0.0]
            if cfg["is_da"]:
                ifiles = [f for f in sorted(glob.glob(inc_patt)) if not f.endswith(".tmp")]
                for fp in ifiles:
                    with nc.Dataset(fp) as ds:
                        for l in range(4):
                            arr = np.asarray(ds.variables[f"anlys_incr_Soil Moisture Layer {l+1}_01"][:]).squeeze()
                            v = np.isfinite(arr) & (arr > -100.0) & (arr < 100.0) & common_mask
                            if np.any(v):
                                inc_l[l] += float(np.sum(arr[v]) / n_common) * DZ_MM[l]

            rs = exp_rsts[exp][m - 1]
            re = exp_rsts[exp][m]
            monthly_rows.append({
                "experiment": exp,
                "month": m,
                "P_mm": p_v,
                "ET_mm": et_v,
                "ESoil_mm": es_v,
                "TVeg_mm": tv_v,
                "ECanop_mm": ec_v,
                "Qs_mm": qs_v,
                "Qsb_mm": qsb_v,
                "dSoil_mm": float(np.mean((re["soil"] - rs["soil"])[tile_sel])),
                "dSnow_mm": float(np.mean((re["snow"] - rs["snow"])[tile_sel])),
                "dAquifer_mm": float(np.mean((re["aquifer"] - rs["aquifer"])[tile_sel])),
                "dCanopy_mm": float(np.mean((re["canopy"] - rs["canopy"])[tile_sel])),
                "dStock_mm": float(np.mean((re["total"] - rs["total"])[tile_sel])),
                "Incr_L1_mm": inc_l[0],
                "Incr_L2_mm": inc_l[1],
                "Incr_L3_mm": inc_l[2],
                "Incr_L4_mm": inc_l[3],
                "Incr_Col_mm": sum(inc_l),
            })

    df_m18 = pd.DataFrame(monthly_rows)
    sum_cols = [c for c in df_m18.columns if c not in ("experiment", "month")]

    out_rows = []
    exps_order = ["OL_DAIC", "ENS_OPL", "ENS_corr", "DA_nocdf", "DA_nocdf_nowilt", "DA_corr"]
    for s_name in SEASONS_ORDER:
        mlist = SEASON_MONTHS[s_name]
        sub_s = df_m18[df_m18["month"].isin(mlist)]
        ref_s = sub_s[sub_s["experiment"] == "OL_DAIC"][sum_cols].sum()
        for exp in exps_order:
            ex_s = sub_s[sub_s["experiment"] == exp][sum_cols].sum()
            wb_res = float(ex_s["P_mm"] - ex_s["ET_mm"] - ex_s["Qs_mm"] - ex_s["Qsb_mm"] - ex_s["dStock_mm"])
            dP = float(ex_s["P_mm"] - ref_s["P_mm"])
            dET = float(ex_s["ET_mm"] - ref_s["ET_mm"])
            dQs = float(ex_s["Qs_mm"] - ref_s["Qs_mm"])
            dQsb = float(ex_s["Qsb_mm"] - ref_s["Qsb_mm"])
            dStock = float(ex_s["dStock_mm"] - ref_s["dStock_mm"])
            resp = dET + dQs + dQsb + dStock - dP
            gap = resp - float(ex_s["Incr_Col_mm"])

            row = {
                "year": 2018,
                "season": s_name,
                "experiment": exp,
                "n_cells_common": n_common,
            }
            for c in sum_cols:
                row[c] = round(float(ex_s[c]), 4)
            row["WB_Residual_mm"] = round(wb_res, 4)
            row["dP_vs_OL_DAIC_mm"] = round(dP, 4)
            row["dET_vs_OL_DAIC_mm"] = round(dET, 4)
            row["dQs_vs_OL_DAIC_mm"] = round(dQs, 4)
            row["dQsb_vs_OL_DAIC_mm"] = round(dQsb, 4)
            row["dStock_vs_OL_DAIC_mm"] = round(dStock, 4)
            row["Response_vs_OL_DAIC_mm"] = round(resp, 4)
            row["Gap_Response_minus_Incr_mm"] = round(gap, 4)
            out_rows.append(row)

    df_b5 = pd.DataFrame(out_rows)
    out_b5 = MANUSCRIPT_DATA_DIR / "water_budget_2018_domain.csv"
    df_b5.to_csv(out_b5, index=False)
    print(f"[OK] Saved Table B.5: {out_b5} ({df_b5.shape})")
    return df_b5


def eval_metrics(sim: np.ndarray, obs: np.ndarray) -> dict:
    v = np.isfinite(sim) & np.isfinite(obs)
    n = int(v.sum())
    if n < 3:
        return {"n_cells": n, "obs_mean_mm": np.nan, "sim_mean_mm": np.nan, "bias_mm": np.nan, "rmse_mm": np.nan, "ubrmse_mm": np.nan, "r_spatial": np.nan}
    s = sim[v].astype(np.float64)
    o = obs[v].astype(np.float64)
    diff = s - o
    bias = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    ubrmse = float(np.sqrt(np.mean((diff - bias) ** 2)))
    r = float(np.corrcoef(s, o)[0, 1]) if (np.std(s) > 0 and np.std(o) > 0) else np.nan
    return {
        "n_cells": n,
        "obs_mean_mm": round(float(np.mean(o)), 3),
        "sim_mean_mm": round(float(np.mean(s)), 3),
        "bias_mm": round(bias, 3),
        "rmse_mm": round(rmse, 3),
        "ubrmse_mm": round(ubrmse, 3),
        "r_spatial": round(r, 4) if np.isfinite(r) else np.nan,
    }


def build_et_evaluation(landmask, lat, lon, et_grids, esoil_grids, tveg_grids):
    print("\n>>> [3/3] Evaluating OL, DA_NoCDF, DA_CDF against GLEAM v4.3a (2016-2020) and WaPOR v3 (2018-2020)...")
    lat_181 = lat[:, 0]
    lon_181 = lon[0, :]

    # --- A. GLEAM v4.3a (0.10 deg, 60x90) ---
    with nc.Dataset(os.path.join(GLEAM_DIR, "E_2018_GLEAM_v4.3a.nc")) as ds_g:
        g_lat_all = np.asarray(ds_g.variables["lat"][:])
        g_lon_all = np.asarray(ds_g.variables["lon"][:])
    lat_idx_g = np.where((g_lat_all >= 30.0) & (g_lat_all <= 36.0))[0]
    lon_idx_g = np.where((g_lon_all >= -10.0) & (g_lon_all <= -1.0))[0]
    g_lats = g_lat_all[lat_idx_g]
    g_lons = g_lon_all[lon_idx_g]

    # Precompute 5km -> 0.10 deg mapping indices (matching script 11)
    cell_map = []
    for j, lc in enumerate(g_lats):
        r_idx = np.where((lat_181 >= lc - 0.05 - 1e-4) & (lat_181 <= lc + 0.05 + 1e-4))[0]
        for i, lonc in enumerate(g_lons):
            c_idx = np.where((lon_181 >= lonc - 0.05 - 1e-4) & (lon_181 <= lonc + 0.05 + 1e-4))[0]
            sub_w = landmask[np.ix_(r_idx, c_idx)]
            if np.any(sub_w):
                rr, cc = np.meshgrid(r_idx, c_idx, indexing="ij")
                cell_map.append((j, i, rr[sub_w], cc[sub_w]))

    def regrid_5km_to_gleam(grid_2d):
        out = np.full((len(g_lats), len(g_lons)), np.nan, dtype=np.float64)
        for j, i, rr, cc in cell_map:
            out[j, i] = float(np.mean(grid_2d[rr, cc]))
        return out

    # Load GLEAM monthly totals for 2016-2020
    gleam_monthly = {}  # (year, month) -> (60, 90)
    for yr in YEARS:
        fp = os.path.join(GLEAM_DIR, f"E_{yr}_GLEAM_v4.3a.nc")
        with nc.Dataset(fp) as ds:
            e_raw = np.asarray(ds.variables["E"][:, lat_idx_g, lon_idx_g], dtype=np.float64)
        leap = (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0))
        dim = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        d0 = 0
        for m, nd in enumerate(dim, start=1):
            sub = e_raw[d0:d0 + nd]
            sub = np.where(sub < -900.0, np.nan, sub)
            with np.errstate(invalid="ignore"):
                m_tot = np.nanmean(sub, axis=0) * nd
            gleam_monthly[(yr, m)] = m_tot
            d0 += nd

    # Regrid model monthly ET to GLEAM grid
    sim_g_monthly = {}  # (exp, year, month) -> (60, 90)
    for exp in ("OL", "DA_NoCDF", "DA_CDF"):
        for yr in YEARS:
            for m in range(1, 13):
                sim_g_monthly[(exp, yr, m)] = regrid_5km_to_gleam(et_grids[(exp, yr, m)])

    # Common valid GLEAM mask across all 60 months
    gleam_valid_mask = np.ones((len(g_lats), len(g_lons)), dtype=bool)
    for yr in YEARS:
        for m in range(1, 13):
            gleam_valid_mask &= np.isfinite(gleam_monthly[(yr, m)]) & np.isfinite(sim_g_monthly[("OL", yr, m)])
    print(f"  [GLEAM v4.3a] Common valid 0.10-deg cells (2016-2020): {int(gleam_valid_mask.sum())}")

    # Save monthly domain-mean ET series (on GLEAM common mask) for Fig 7
    ts_rows = []
    for yr in YEARS:
        for m in range(1, 13):
            ts_rows.append({
                "year": yr,
                "month": m,
                "GLEAM_mm": round(float(np.mean(gleam_monthly[(yr, m)][gleam_valid_mask])), 4),
                "OL_mm": round(float(np.mean(sim_g_monthly[("OL", yr, m)][gleam_valid_mask])), 4),
                "DA_NoCDF_mm": round(float(np.mean(sim_g_monthly[("DA_NoCDF", yr, m)][gleam_valid_mask])), 4),
                "DA_CDF_mm": round(float(np.mean(sim_g_monthly[("DA_CDF", yr, m)][gleam_valid_mask])), 4),
            })
    pd.DataFrame(ts_rows).to_csv(CACHE_DIR / "et_monthly_series_2016_2020.csv", index=False)

    et_rows = []
    for yr in YEARS:
        for s_name in SEASONS_ORDER:
            mlist = SEASON_MONTHS[s_name]
            obs_s = sum(gleam_monthly[(yr, m)] for m in mlist)
            obs_s_masked = np.where(gleam_valid_mask, obs_s, np.nan)
            obs_ts = np.array([float(np.mean(gleam_monthly[(yr, m)][gleam_valid_mask])) for m in mlist])
            for exp in ("OL", "DA_NoCDF", "DA_CDF"):
                sim_s = sum(sim_g_monthly[(exp, yr, m)] for m in mlist)
                sim_s_masked = np.where(gleam_valid_mask, sim_s, np.nan)
                met = eval_metrics(sim_s_masked, obs_s_masked)
                sim_ts = np.array([float(np.mean(sim_g_monthly[(exp, yr, m)][gleam_valid_mask])) for m in mlist])
                r_temp = float(np.corrcoef(sim_ts, obs_ts)[0, 1]) if (len(mlist) >= 3 and np.std(sim_ts) > 0 and np.std(obs_ts) > 0) else np.nan
                et_rows.append({
                    "reference": "GLEAM_v4.3a",
                    "component": "ET_total",
                    "year": str(yr),
                    "season": s_name,
                    "experiment": exp,
                    **met,
                    "r_temporal_monthly": round(r_temp, 4) if np.isfinite(r_temp) else np.nan,
                })

    # 2016-2020 multi-year mean against GLEAM
    for s_name in SEASONS_ORDER:
        mlist = SEASON_MONTHS[s_name]
        obs_mean = sum(gleam_monthly[(yr, m)] for yr in YEARS for m in mlist) / len(YEARS)
        obs_mean_m = np.where(gleam_valid_mask, obs_mean, np.nan)
        obs_60 = np.array([float(np.mean(gleam_monthly[(yr, m)][gleam_valid_mask])) for yr in YEARS for m in mlist])
        for exp in ("OL", "DA_NoCDF", "DA_CDF"):
            sim_mean = sum(sim_g_monthly[(exp, yr, m)] for yr in YEARS for m in mlist) / len(YEARS)
            sim_mean_m = np.where(gleam_valid_mask, sim_mean, np.nan)
            met = eval_metrics(sim_mean_m, obs_mean_m)
            sim_60 = np.array([float(np.mean(sim_g_monthly[(exp, yr, m)][gleam_valid_mask])) for yr in YEARS for m in mlist])
            r_temp = float(np.corrcoef(sim_60, obs_60)[0, 1]) if (np.std(sim_60) > 0 and np.std(obs_60) > 0) else np.nan
            et_rows.append({
                "reference": "GLEAM_v4.3a",
                "component": "ET_total",
                "year": "2016-2020_mean",
                "season": s_name,
                "experiment": exp,
                **met,
                "r_temporal_monthly": round(r_temp, 4) if np.isfinite(r_temp) else np.nan,
            })

    # --- B. FAO WaPOR v3 (2018-2020 annual: AETI, E, T, E+T on 5 km Noah-MP grid) ---
    lon_0_w = -7.500932622398005
    lat_0_w = 36.02244289319281
    d_w = 0.002245788210298804

    def aggregate_wapor_to_5km(tif_path: str) -> np.ndarray:
        raw = tifffile.imread(tif_path)
        w_h, w_w = raw.shape
        out = np.full((121, 181), np.nan, dtype=np.float64)
        for j, lat_c in enumerate(lat_181):
            r0 = int(np.clip(np.floor((lat_0_w - (lat_c + 0.025)) / d_w), 0, w_h))
            r1 = int(np.clip(np.ceil((lat_0_w - (lat_c - 0.025)) / d_w), 0, w_h))
            if r0 >= r1:
                continue
            for i, lon_c in enumerate(lon_181):
                if not landmask[j, i]:
                    continue
                c0 = int(np.clip(np.floor(((lon_c - 0.025) - lon_0_w) / d_w), 0, w_w))
                c1 = int(np.clip(np.ceil(((lon_c + 0.025) - lon_0_w) / d_w), 0, w_w))
                if c0 >= c1:
                    continue
                blk = raw[r0:r1, c0:c1]
                v = np.isfinite(blk) & (blk >= 0.0) & (blk < 5000.0)
                if np.sum(v) >= 10:
                    out[j, i] = float(np.mean(blk[v]))
        return out

    wapor_years = [2018, 2019, 2020]
    wapor_grids = {k: {} for k in ("AETI", "E", "T")}
    for yr in wapor_years:
        wapor_grids["AETI"][yr] = aggregate_wapor_to_5km(os.path.join(WAPOR_AETI_DIR, f"WaPOR_v3_AETI_{yr}.tif"))
        wapor_grids["E"][yr] = aggregate_wapor_to_5km(os.path.join(WAPOR_E_DIR, f"WaPOR_v3_E_{yr}.tif"))
        wapor_grids["T"][yr] = aggregate_wapor_to_5km(os.path.join(WAPOR_T_DIR, f"WaPOR_v3_T_{yr}.tif"))

    # Common valid WaPOR mask across 2018-2020 and AETI/E/T
    wapor_common = landmask.copy()
    for yr in wapor_years:
        for k in ("AETI", "E", "T"):
            wapor_common &= np.isfinite(wapor_grids[k][yr])
    print(f"  [WaPOR v3] Common valid 5-km cells (2018-2020, AETI/E/T): {int(wapor_common.sum())}")

    comp_specs = [
        ("ET_total_AETI", lambda exp, yr: sum(et_grids[(exp, yr, m)] for m in range(1, 13)), lambda yr: wapor_grids["AETI"][yr]),
        ("ET_soil_plus_transp", lambda exp, yr: sum(esoil_grids[(exp, yr, m)] + tveg_grids[(exp, yr, m)] for m in range(1, 13)), lambda yr: wapor_grids["E"][yr] + wapor_grids["T"][yr]),
        ("E_soil", lambda exp, yr: sum(esoil_grids[(exp, yr, m)] for m in range(1, 13)), lambda yr: wapor_grids["E"][yr]),
        ("T_veg", lambda exp, yr: sum(tveg_grids[(exp, yr, m)] for m in range(1, 13)), lambda yr: wapor_grids["T"][yr]),
    ]

    for comp_name, sim_fn, obs_fn in comp_specs:
        for yr in wapor_years:
            obs_m = np.where(wapor_common, obs_fn(yr), np.nan)
            for exp in ("OL", "DA_NoCDF", "DA_CDF"):
                sim_m = np.where(wapor_common, sim_fn(exp, yr), np.nan)
                met = eval_metrics(sim_m, obs_m)
                et_rows.append({
                    "reference": "WaPOR_v3",
                    "component": comp_name,
                    "year": str(yr),
                    "season": "Annual",
                    "experiment": exp,
                    **met,
                    "r_temporal_monthly": np.nan,
                })
        # 2018-2020 multi-year mean
        obs_3yr = np.where(wapor_common, sum(obs_fn(yr) for yr in wapor_years) / 3.0, np.nan)
        for exp in ("OL", "DA_NoCDF", "DA_CDF"):
            sim_3yr = np.where(wapor_common, sum(sim_fn(exp, yr) for yr in wapor_years) / 3.0, np.nan)
            met = eval_metrics(sim_3yr, obs_3yr)
            et_rows.append({
                "reference": "WaPOR_v3",
                "component": comp_name,
                "year": "2018-2020_mean",
                "season": "Annual",
                "experiment": exp,
                **met,
                "r_temporal_monthly": np.nan,
            })

    df_b6 = pd.DataFrame(et_rows)
    out_b6 = MANUSCRIPT_DATA_DIR / "et_evaluation.csv"
    df_b6.to_csv(out_b6, index=False)
    print(f"[OK] Saved Table B.6: {out_b6} ({df_b6.shape})")
    return df_b6


def main():
    t0 = time.time()
    print("=" * 80)
    print("SCRIPT 44: Water Budgets (2016-2020 & 2018) and ET Evaluation")
    print("=" * 80)

    landmask, tex, elev, lat, lon = load_static()
    df_b4, et_grids, esoil_grids, tveg_grids, p_ol_grids = build_2016_2020_water_budget_and_grids(landmask)

    # Save 2016-2020 mean annual precipitation & static fields for Figure 1
    p_ann_mean = sum(p_ol_grids[(yr, m)] for yr in YEARS for m in range(1, 13)) / float(len(YEARS))
    np.savez_compressed(
        CACHE_DIR / "domain_climatology_2016_2020.npz",
        lat=lat,
        lon=lon,
        landmask=landmask,
        tex=tex,
        elev_m=elev,
        p_annual_mean_mm=p_ann_mean.astype(np.float32),
    )
    print(f"[OK] Saved domain climatology cache: {CACHE_DIR / 'domain_climatology_2016_2020.npz'}")

    build_2018_domain_water_budget(landmask)
    build_et_evaluation(landmask, lat, lon, et_grids, esoil_grids, tveg_grids)
    print(f"\n[DONE] Completed in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
