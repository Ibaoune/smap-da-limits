#!/usr/bin/env python3
"""
Build the 2018 17-column annual upstream catchment water balance summary (with Delta_WA).

Description:
    Aggregates the 8-experiment monthly upstream catchment water balance table
    (Lalla Chafia and Sidi Jabeur) into annual 2018 totals and adds groundwater
    storage change (Delta_WA_mm) extracted from 2018-01-01 and 2019-01-01 LIS restarts.
Inputs:
    inputs.ldt_hymap, inputs.opl_2016_2020, inputs.da_nocdf_2016_2020,
    inputs.da_cdf_2016_2020, inputs.sensitivity_2018_root via configs/paths.yaml;
    results/streamflow_and_catchments/water_balance_upstream_catchments_2018.csv.
Outputs:
    results/streamflow_and_catchments/water_balance_upstream_catchments_annual_summary_2018.csv.
Usage:
    python scripts/14b_upstream_catchments_annual_summary_2018.py
Dependencies:
    numpy, pandas, netCDF4; internal module smap_da_limits.paths.
Provenance:
    Adapted from the NoahMP_Morocco simulation repository
    (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-13    Last modified: 2026-12-13
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths as _load_paths

PATHS = _load_paths()
TABLES_DIR = str(PATHS.out_key("streamflow_and_catchments", mkdir=True))

import os
import netCDF4 as nc
import numpy as np
import pandas as pd

LDT_FILE = str(PATHS.input_key("ldt_hymap"))
SENS_ROOT = str(PATHS.input_key("sensitivity_2018_root"))
OPL_DIR = str(PATHS.input_key("opl_2016_2020"))
DA_NOCDF_DIR = str(PATHS.input_key("da_nocdf_2016_2020"))
DA_CDF_DIR = str(PATHS.input_key("da_cdf_2016_2020"))

with nc.Dataset(LDT_FILE) as ds:
    area_180 = ds["HYMAP_grid_area"][:].filled(0.0)
    flow_x = ds["HYMAP_flow_direction_x"][:]
    flow_y = ds["HYMAP_flow_direction_y"][:]

R, C = flow_x.shape
down_r = np.full((R, C), -1, dtype=int)
down_c = np.full((R, C), -1, dtype=int)
for c in range(C):
    for r in range(R):
        if not np.ma.is_masked(flow_x[r, c]) and flow_x[r, c] != -9999.0:
            vx, vy = int(round(flow_x[r, c])), int(round(flow_y[r, c]))
            if 1 <= vx <= C and 1 <= vy <= R:
                down_c[r, c], down_r[r, c] = vx - 1, vy - 1

parents = {}
for r in range(R):
    for c in range(C):
        pr, pc = down_r[r, c], down_c[r, c]
        if pr >= 0 and pc >= 0:
            parents.setdefault((pr, pc), []).append((r, c))


def get_catchment(outlet_r, outlet_c):
    vis = set([(outlet_r, outlet_c)])
    q = [(outlet_r, outlet_c)]
    while q:
        curr = q.pop(0)
        if curr in parents:
            for p in parents[curr]:
                if p not in vis:
                    vis.add(p)
                    q.append(p)
    return vis


cells_lalla = get_catchment(75, 71)
cells_jabeur = get_catchment(71, 71)

weights_181 = {}
for cname, ccells in [("Lalla Chafia", cells_lalla), ("Sidi Jabeur", cells_jabeur)]:
    w = np.zeros((121, 181), dtype=float)
    for r, c in ccells:
        w[r, c] += 0.25 * area_180[r, c]
        w[r, c + 1] += 0.25 * area_180[r, c]
        w[r + 1, c] += 0.25 * area_180[r, c]
        w[r + 1, c + 1] += 0.25 * area_180[r, c]
    weights_181[cname] = w / np.sum(w)

# Tile-to-grid mapping
f_sample = os.path.join(SENS_ROOT, "OL_DAIC_2018/restart/LIS_RST_NOAHMP401_201801010000.d01.nc")
with nc.Dataset(f_sample) as ds:
    tile_c = np.round((ds["lon"][:] - (-10.0)) / 0.05).astype(int)
    tile_r = np.round((ds["lat"][:] - 30.0) / 0.05).astype(int)


def read_wa_grid(fp):
    with nc.Dataset(fp) as ds:
        wa = ds["WA"][:]
        if wa.size == 16030 * 20:
            wa_m = wa.reshape(16030, 20).mean(axis=1)
        else:
            wa_m = np.squeeze(wa)
        grid = np.zeros((121, 181), dtype=float)
        grid[tile_r, tile_c] = wa_m
        return grid


RST_DA_INIT = os.path.join(DA_NOCDF_DIR, "restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc")
RESTART_PAIRS = {
    "OL_DAIC": (
        os.path.join(SENS_ROOT, "OL_DAIC_2018/restart/LIS_RST_NOAHMP401_201801010000.d01.nc"),
        os.path.join(SENS_ROOT, "OL_DAIC_2018/output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "OPL": (
        os.path.join(OPL_DIR, "output/2017-12/SURFACEMODEL/201801/LIS_RST_NOAHMP401_201801010000.d01.nc"),
        os.path.join(OPL_DIR, "output/2018-12/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "ENS_OPL": (
        RST_DA_INIT,
        os.path.join(SENS_ROOT, "ENS_OPL_2018/output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "ENS_corr": (
        RST_DA_INIT,
        os.path.join(SENS_ROOT, "ENS_corr_2018/output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "DA_nocdf": (
        RST_DA_INIT,
        os.path.join(DA_NOCDF_DIR, "output/2018-12/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "DA_cdf": (
        os.path.join(DA_CDF_DIR, "restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc"),
        os.path.join(DA_CDF_DIR, "output/2018-12/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "DA_nocdf_nowilt": (
        RST_DA_INIT,
        os.path.join(SENS_ROOT, "DA_nocdf_nowilt_2018/output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
    "DA_corr": (
        RST_DA_INIT,
        os.path.join(SENS_ROOT, "DA_corr_2018/output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"),
    ),
}

delta_wa_map = {}
for exp, (r0, r1) in RESTART_PAIRS.items():
    g0 = read_wa_grid(r0)
    g1 = read_wa_grid(r1)
    dg = g1 - g0
    for cname, w in weights_181.items():
        delta_wa_map[(cname, exp)] = float(np.sum(dg * w))

wb_csv = os.path.join(TABLES_DIR, "water_balance_upstream_catchments_2018.csv")
df_wb = pd.read_csv(wb_csv)

exp_order = ["OL_DAIC", "OPL", "ENS_OPL", "ENS_corr", "DA_nocdf", "DA_cdf", "DA_nocdf_nowilt", "DA_corr"]
rows = []
for st_name in ["Lalla Chafia", "Sidi Jabeur"]:
    for exp in exp_order:
        sub = df_wb[(df_wb["station"] == st_name) & (df_wb["experiment"] == exp)]
        ann_r = float(sub["WaterBalance_Residual_mm"].sum())
        rows.append({
            "station": st_name,
            "experiment": exp,
            "P_mm": round(float(sub["P_mm"].sum()), 2),
            "ET_mm": round(float(sub["ET_mm"].sum()), 2),
            "Qs_mm": round(float(sub["Qs_mm"].sum()), 2),
            "Qsb_mm": round(float(sub["Qsb_mm"].sum()), 2),
            "TotalRunoff_mm": round(float(sub["TotalRunoff_mm"].sum()), 2),
            "Delta_WA_mm": round(delta_wa_map[(st_name, exp)], 2),
            "Delta_S_mm": round(float(sub["Delta_S_mm"].sum()), 2),
            "Incr_Layer1_mm": round(float(sub["Incr_Layer1_mm"].sum()), 2),
            "Incr_Layer2_mm": round(float(sub["Incr_Layer2_mm"].sum()), 2),
            "Incr_Layer3_mm": round(float(sub["Incr_Layer3_mm"].sum()), 2),
            "Incr_Layer4_mm": round(float(sub["Incr_Layer4_mm"].sum()), 2),
            "Incr_Total_mm": round(float(sub["Incr_Total_mm"].sum()), 2),
            "WaterBalance_Residual_mm": round(ann_r, 2),
            "valid_closure_lt_1mm": abs(ann_r) < 1.0,
            "Delta_R_vs_OL_DAIC_mm": round(float(sub["Delta_R_vs_OL_DAIC_mm"].sum()), 2),
        })

df_out = pd.DataFrame(rows)
out_csv = os.path.join(TABLES_DIR, "water_balance_upstream_catchments_annual_summary_2018.csv")
df_out.to_csv(out_csv, index=False)
print(f"[OK] Saved 17-column annual upstream summary: {out_csv} ({len(df_out)} rows)")
