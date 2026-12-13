#!/usr/bin/env python3
"""
Compute 2018 monthly upstream catchment water balance for the six base experiments.

Description:
    Calculates area-weighted monthly fluxes (P, ET, Qs, Qsb), exact end-of-month
    restart storage changes (SMC + WA + CANWAT + SNEQV), and archived EnKF
    increments over Lalla Chafia and Sidi Jabeur for OPL, OL_DAIC, ENS_OPL,
    DA_nocdf, DA_cdf, and DA_nocdf_nowilt.
Inputs:
    inputs.ldt_hymap, inputs.opl_2016_2020, inputs.da_nocdf_2016_2020,
    inputs.da_cdf_2016_2020, inputs.sensitivity_2018_root, inputs.runoff_remap_dir
    via configs/paths.yaml.
Outputs:
    results/streamflow_and_catchments/water_balance_upstream_catchments_2018.csv,
    results/streamflow_and_catchments/water_balance_upstream_catchments_annual_summary_2018.csv.
Usage:
    python scripts/14a_upstream_catchments_base_water_balance_2018.py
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
OUT_TABLES_DIR = str(PATHS.out_key("streamflow_and_catchments", mkdir=True))

import glob
import os
import netCDF4 as nc
import numpy as np
import pandas as pd

BASE_DIR = str(PATHS.noahmp_root)
LDT_FILE = str(PATHS.input_key("ldt_hymap"))
TABLES_DIR = OUT_TABLES_DIR
os.makedirs(TABLES_DIR, exist_ok=True)

# 1. HyMAP D8 catchment delineation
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

catchments = {
    "b_l_chafia": ("Lalla Chafia", cells_lalla),
    "b_s_jabeur": ("Sidi Jabeur", cells_jabeur),
}

masks_180 = {}
weights_180 = {}
weights_181 = {}

for cid, (cname, ccells) in catchments.items():
    m180 = np.zeros((120, 180), dtype=bool)
    for r, c in ccells:
        m180[r, c] = True
    masks_180[cid] = m180

    tot_area = sum(area_180[r, c] for r, c in ccells)
    w180 = np.zeros((120, 180), dtype=float)
    for r, c in ccells:
        w180[r, c] = area_180[r, c] / tot_area
    weights_180[cid] = w180

    w181 = np.zeros((121, 181), dtype=float)
    for r, c in ccells:
        w181[r, c] += 0.25 * area_180[r, c]
        w181[r, c + 1] += 0.25 * area_180[r, c]
        w181[r + 1, c] += 0.25 * area_180[r, c]
        w181[r + 1, c + 1] += 0.25 * area_180[r, c]
    weights_181[cid] = w181 / np.sum(w181)

dz = np.array([0.1, 0.3, 0.6, 1.0])

SENS_ROOT = str(PATHS.input_key("sensitivity_2018_root"))
REMAP_ROOT = str(PATHS.input_key("runoff_remap_dir"))

EXP_DIRS = {
    "OPL": str(PATHS.input_key("opl_2016_2020")),
    "OL_DAIC": os.path.join(SENS_ROOT, "OL_DAIC_2018"),
    "ENS_OPL": os.path.join(SENS_ROOT, "ENS_OPL_2018"),
    "DA_nocdf": str(PATHS.input_key("da_nocdf_2016_2020")),
    "DA_cdf": str(PATHS.input_key("da_cdf_2016_2020")),
    "DA_nocdf_nowilt": os.path.join(SENS_ROOT, "DA_nocdf_nowilt_2018"),
}

REMAP_DIRS = {
    "OPL": os.path.join(REMAP_ROOT, "OPL_noirr_2016_2020/SURFACEMODEL"),
    "OL_DAIC": os.path.join(REMAP_ROOT, "OL_DAIC_2018/SURFACEMODEL"),
    "ENS_OPL": os.path.join(REMAP_ROOT, "ENS_OPL_2018/SURFACEMODEL"),
    "DA_nocdf": os.path.join(REMAP_ROOT, "DA_nocdf_noirr_2016_2020/SURFACEMODEL"),
    "DA_cdf": os.path.join(REMAP_ROOT, "DA_cdf_noirr_2016_2020/SURFACEMODEL"),
    "DA_nocdf_nowilt": os.path.join(REMAP_ROOT, "DA_nocdf_nowilt_2018/SURFACEMODEL"),
}

# Mapping 16030 land tiles to (121, 181)
f_sample = os.path.join(EXP_DIRS["OL_DAIC"], "restart/LIS_RST_NOAHMP401_201801010000.d01.nc")
with nc.Dataset(f_sample) as ds:
    lat_tile = ds["lat"][:]
    lon_tile = ds["lon"][:]
    tile_c = np.round((lon_tile - (-10.0)) / 0.05).astype(int)
    tile_r = np.round((lat_tile - 30.0) / 0.05).astype(int)


def read_restart_stock(fp):
    with nc.Dataset(fp) as ds:
        smc = ds["SMC"][:]
        wa = ds["WA"][:]
        can = ds["CANWAT"][:]
        sn = ds["SNEQV"][:]
        if smc.shape[1] == 320600:
            smc = smc.reshape(4, 16030, 20).mean(axis=2)
            wa = wa.reshape(16030, 20).mean(axis=1)
            can = can.reshape(16030, 20).mean(axis=1)
            sn = sn.reshape(16030, 20).mean(axis=1)
        tot_mm = np.sum(smc * dz[:, None], axis=0) * 1000.0 + wa + can + sn
        stock_2d = np.full((121, 181), np.nan)
        stock_2d[tile_r, tile_c] = tot_mm
        return stock_2d


# Monthly restarts for each experiment (13 timestamps)
print("Identifying restarts for base experiments...")
exp_restarts = {}

rst_opl = [os.path.join(EXP_DIRS["OPL"], "output/2017-12/SURFACEMODEL/201801/LIS_RST_NOAHMP401_201801010000.d01.nc")]
for m in range(1, 12):
    m_lbl = f"2018-{m:02d}"
    ym = f"2018{m:02d}"
    f = sorted(glob.glob(os.path.join(EXP_DIRS["OPL"], f"output/{m_lbl}/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.nc")))
    rst_opl.append(f[-1])
rst_opl.append(os.path.join(EXP_DIRS["OPL"], "output/2018-12/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"))
exp_restarts["OPL"] = rst_opl

rst_ol = [os.path.join(EXP_DIRS["OL_DAIC"], "restart/LIS_RST_NOAHMP401_201801010000.d01.nc")]
for m in range(1, 12):
    ym = f"2018{m:02d}"
    f = sorted(glob.glob(os.path.join(EXP_DIRS["OL_DAIC"], f"output/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.nc")))
    rst_ol.append(f[-1])
rst_ol.append(os.path.join(EXP_DIRS["OL_DAIC"], "output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"))
exp_restarts["OL_DAIC"] = rst_ol

rst_ens_init = os.path.join(EXP_DIRS["DA_nocdf"], "restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc")
rst_ens = [rst_ens_init]
for m in range(1, 12):
    ym = f"2018{m:02d}"
    f = sorted(glob.glob(os.path.join(EXP_DIRS["ENS_OPL"], f"output/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.nc")))
    rst_ens.append(f[-1])
rst_ens.append(os.path.join(EXP_DIRS["ENS_OPL"], "output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"))
exp_restarts["ENS_OPL"] = rst_ens

rst_da_nocdf = [os.path.join(EXP_DIRS["DA_nocdf"], "restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc")]
for m in range(1, 12):
    m_lbl = f"2018-{m:02d}"
    ym = f"2018{m:02d}"
    f = sorted(glob.glob(os.path.join(EXP_DIRS["DA_nocdf"], f"output/{m_lbl}/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.nc")))
    rst_da_nocdf.append(f[-1])
rst_da_nocdf.append(os.path.join(EXP_DIRS["DA_nocdf"], "output/2018-12/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"))
exp_restarts["DA_nocdf"] = rst_da_nocdf

rst_da_cdf = [os.path.join(EXP_DIRS["DA_cdf"], "restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc")]
for m in range(1, 12):
    m_lbl = f"2018-{m:02d}"
    ym = f"2018{m:02d}"
    f = sorted(glob.glob(os.path.join(EXP_DIRS["DA_cdf"], f"output/{m_lbl}/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.nc")))
    rst_da_cdf.append(f[-1])
rst_da_cdf.append(os.path.join(EXP_DIRS["DA_cdf"], "output/2018-12/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"))
exp_restarts["DA_cdf"] = rst_da_cdf

rst_nowilt = [rst_ens_init]
for m in range(1, 12):
    ym = f"2018{m:02d}"
    f = sorted(glob.glob(os.path.join(EXP_DIRS["DA_nocdf_nowilt"], f"output/SURFACEMODEL/{ym}/LIS_RST_NOAHMP401_*.nc")))
    rst_nowilt.append(f[-1])
rst_nowilt.append(os.path.join(EXP_DIRS["DA_nocdf_nowilt"], "output/SURFACEMODEL/201901/LIS_RST_NOAHMP401_201901010000.d01.nc"))
exp_restarts["DA_nocdf_nowilt"] = rst_nowilt

exp_stocks = {}
for exp, flist in exp_restarts.items():
    exp_stocks[exp] = [read_restart_stock(f) for f in flist]


def get_enkf_increments(exp, year, month, w181):
    if exp not in ["DA_nocdf", "DA_cdf", "DA_nocdf_nowilt"]:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    ym = f"{year}{month:02d}"
    m_label = f"{year}-{month:02d}"
    exp_dir = EXP_DIRS[exp]

    if exp in ["DA_nocdf_nowilt"]:
        files = sorted(glob.glob(os.path.join(exp_dir, f"output/EnKF/{ym}/LIS_DA_EnKF_*_incr.*.nc")))
    else:
        files = sorted(glob.glob(os.path.join(exp_dir, f"output/{m_label}/EnKF/{ym}/LIS_DA_EnKF_*_incr.*.nc")))

    i1, i2, i3, i4 = 0.0, 0.0, 0.0, 0.0
    for f in files:
        with nc.Dataset(f) as ds:
            v1 = ds["anlys_incr_Soil Moisture Layer 1_01"][:].squeeze()
            v2 = ds["anlys_incr_Soil Moisture Layer 2_01"][:].squeeze()
            var_l3 = ds["anlys_incr_Soil Moisture Layer 3_01"][:].squeeze()
            v4 = ds["anlys_incr_Soil Moisture Layer 4_01"][:].squeeze()
            i1 += float(np.sum(v1 * w181)) * dz[0] * 1000.0
            i2 += float(np.sum(v2 * w181)) * dz[1] * 1000.0
            i3 += float(np.sum(var_l3 * w181)) * dz[2] * 1000.0
            i4 += float(np.sum(v4 * w181)) * dz[3] * 1000.0
    return (i1, i2, i3, i4, i1 + i2 + i3 + i4)


# Precompute unperturbed monthly P from OPL
monthly_P = {cid: [] for cid in catchments}
for m in range(1, 13):
    m_lbl = f"2018-{m:02d}"
    opl_files = sorted(glob.glob(os.path.join(EXP_DIRS["OPL"], f"output/{m_lbl}/SURFACEMODEL/*/LIS_HIST_*.d01.nc")))
    p_grids = np.zeros((121, 181))
    for f in opl_files:
        with nc.Dataset(f) as ds:
            p_grids += ds["TotalPrecip_tavg"][:].squeeze() * 86400.0
    for cid in catchments:
        monthly_P[cid].append(float(np.sum(p_grids * weights_181[cid])))

exps = ["OPL", "OL_DAIC", "ENS_OPL", "DA_nocdf", "DA_cdf", "DA_nocdf_nowilt"]
records = []

for m in range(1, 13):
    ym_str = f"2018-{m:02d}"
    ym = f"2018{m:02d}"

    for exp in exps:
        r_dir = REMAP_DIRS[exp]
        remap_files = sorted(glob.glob(os.path.join(r_dir, f"{ym}/*.d01.nc")))
        if m < 12:
            f_next = os.path.join(r_dir, f"2018{m+1:02d}/LIS_HIST_2018{m+1:02d}010000.d01.nc")
        else:
            f_next = os.path.join(r_dir, "201901/LIS_HIST_201901010000.d01.nc")
        if os.path.exists(f_next):
            remap_files.append(f_next)
        remap_files = [f for f in remap_files if not os.path.basename(f).startswith(f"LIS_HIST_{ym}010000")]

        qs_grid = np.zeros((120, 180))
        qsb_grid = np.zeros((120, 180))
        for f in remap_files:
            with nc.Dataset(f) as ds:
                qs_grid += np.squeeze(ds["Qs_tavg"][:]) * 86400.0
                qsb_grid += np.squeeze(ds["Qsb_tavg"][:]) * 86400.0

        exp_dir = EXP_DIRS[exp]
        if exp in ["OPL", "DA_nocdf", "DA_cdf"]:
            nat_files = sorted(glob.glob(os.path.join(exp_dir, f"output/{ym_str}/SURFACEMODEL/*/LIS_HIST_*.d01.nc")))
        else:
            if m < 12:
                nat_files = sorted(glob.glob(os.path.join(exp_dir, f"output/SURFACEMODEL/{ym}/LIS_HIST_*.d01.nc")))[1:]
                f_nat_next = sorted(glob.glob(os.path.join(exp_dir, f"output/SURFACEMODEL/2018{m+1:02d}/LIS_HIST_*.d01.nc")))[0]
                nat_files.append(f_nat_next)
            else:
                nat_files = sorted(glob.glob(os.path.join(exp_dir, f"output/SURFACEMODEL/{ym}/LIS_HIST_*.d01.nc")))[1:]
                f_nat_next = os.path.join(exp_dir, "output/SURFACEMODEL/201901/LIS_HIST_201901010000.d01.nc")
                nat_files.append(f_nat_next)

        et_grid = np.zeros((121, 181))
        for f in nat_files:
            with nc.Dataset(f) as ds:
                et_grid += ds["Evap_tavg"][:].squeeze() * 86400.0

        ds_grid = exp_stocks[exp][m] - exp_stocks[exp][m - 1]

        for cid, (cname, _) in catchments.items():
            w180 = weights_180[cid]
            w181 = weights_181[cid]

            p_val = monthly_P[cid][m - 1]
            et_val = float(np.sum(et_grid * w181))
            qs_val = float(np.sum(qs_grid * w180))
            qsb_val = float(np.sum(qsb_grid * w180))
            delta_s_val = float(np.nansum(ds_grid * w181))

            i1, i2, i3, i4, itot = get_enkf_increments(exp, 2018, m, w181)
            residual = p_val - et_val - (qs_val + qsb_val) + itot - delta_s_val

            records.append({
                "station": cname,
                "station_id": cid,
                "experiment": exp,
                "year_month": ym_str,
                "P_mm": round(p_val, 4),
                "ET_mm": round(et_val, 4),
                "Qs_mm": round(qs_val, 4),
                "Qsb_mm": round(qsb_val, 4),
                "TotalRunoff_mm": round(qs_val + qsb_val, 4),
                "Delta_S_mm": round(delta_s_val, 4),
                "Incr_Layer1_mm": round(i1, 4),
                "Incr_Layer2_mm": round(i2, 4),
                "Incr_Layer3_mm": round(i3, 4),
                "Incr_Layer4_mm": round(i4, 4),
                "Incr_Total_mm": round(itot, 4),
                "WaterBalance_Residual_mm": round(residual, 4),
            })

df = pd.DataFrame(records)
ol_res = df[df["experiment"] == "OL_DAIC"].set_index(["station_id", "year_month"])["WaterBalance_Residual_mm"].to_dict()
df["Delta_R_vs_OL_DAIC_mm"] = df.apply(
    lambda row: round(row["WaterBalance_Residual_mm"] - ol_res.get((row["station_id"], row["year_month"]), 0.0), 4),
    axis=1,
)

out_csv = os.path.join(TABLES_DIR, "water_balance_upstream_catchments_2018.csv")
df.to_csv(out_csv, index=False)
print(f"[OK] Saved base upstream catchment water balance: {out_csv} ({len(df)} rows)")
