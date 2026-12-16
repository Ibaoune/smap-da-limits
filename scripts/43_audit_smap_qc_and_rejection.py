#!/usr/bin/env python3
"""
Audit all LIS SMAP observation screening criteria and wilting-point rejection (2016-2020).

Description:
    Reproduces the exact NASA LISF 7.5 observation processing pipeline for SMAP
    SPL3SMP_E across 2016-2020 for both DA-NoCDF and DA-CDF:
      1. Read-stage HDF5 screening (read_NASASMAPsm.F90:257-300, 1148-1167):
         missing/swath gap, VWC > 5 kg/m2, retrieval_qual_flag bit 0 != 0,
         and descending AM vs ascending PM pass selection.
      2. Monthly CDF-matching rescaling for DA-CDF (LIS_dataAssimMod.F90:628-781):
         missing/zero-delta CDF, narrow IQR (<5% of dynamic range), and physical
         bounds (MIN_SM_VALUE = 0.0001, MAX_SM_VALUE = 0.45 m3/m3).
      3. Noah-MP 4.0.1 model-based QC (noahmp401_qc_soilmobs.F90:226-276):
         rain, frozen soil/temperature, forest (vegt <= 4), snow, high greenness
         (fveg > 0.9), upper porosity bound (smcmax - smobs < 0.02), and lower
         wilting-point bound (smobs - smcwlt < 0.02), evaluated on native SMAP
         for DA-NoCDF and on CDF-rescaled SMAP for DA-CDF.
    Reconciles every single observation against DAOBS R1/R2 records, diagnoses
    the discrepancy between native-proxy rejection (fig02) and true CDF-rescaled
    wilting-point rejection, and writes manuscript/data/rejection_by_texture_season.csv.
Inputs:
    inputs.lis_input, inputs.soilparm_tbl, inputs.smap_dir, inputs.da_nocdf_2016_2020,
    inputs.da_cdf_2016_2020, and NorthMor CDF NetCDFs via configs/paths.yaml.
Outputs:
    manuscript/data/rejection_by_texture_season.csv;
    results/caches/smap_qc_full_audit_2016_2020.csv;
    results/caches/smap_am_pm_counts_2016_2020.csv;
    results/caches/smap_cdf_discrepancy_audit_2016_2020.csv;
    results/caches/smap_rejection_maps_2016_2020.npz.
Usage:
    python scripts/43_audit_smap_qc_and_rejection.py
Dependencies:
    numpy, pandas, netCDF4, h5py; internal module smap_da_limits.paths.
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

import h5py
import netCDF4 as nc
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
REPO_ROOT = PATHS.repo_root
MANUSCRIPT_DATA_DIR = REPO_ROOT / "manuscript" / "data"
MANUSCRIPT_DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches", mkdir=True)

LIS_INPUT = str(PATHS.input_key("lis_input"))
SOILPARM_PATH = str(PATHS.input_key("soilparm_tbl"))
SMAP_DIR = str(PATHS.input_key("smap_dir"))
DA_NOCDF_OUT = str(PATHS.input_key("da_nocdf_2016_2020") / "output")
DA_CDF_OUT = str(PATHS.input_key("da_cdf_2016_2020") / "output")
MODEL_CDF_NC = str(
    PATHS.input_key("matrix_root")
    / "CDF"
    / "OUTPUT_model_NorthMor"
    / "noahmp_model_cdf_NorthMor.nc"
)
OBS_CDF_NC = str(
    PATHS.input_key("matrix_root")
    / "CDF"
    / "OUTPUT_obs_NorthMor"
    / "smap_obs_cdf_NorthMor.nc"
)

# Exact Fortran constants from read_NASASMAPsm.F90:68
MAX_SM_VALUE = 0.45
MIN_SM_VALUE = 0.0001
TKFRZ = 273.15

TEXTURE_NAMES = {
    1: "Sand",
    2: "Loamy Sand",
    3: "Sandy Loam",
    4: "Silt Loam",
    5: "Silt",
    6: "Loam",
    7: "Sandy Clay Loam",
    8: "Silty Clay Loam",
    9: "Clay Loam",
    10: "Sandy Clay",
    11: "Silty Clay",
    12: "Clay",
}

NOMINAL_CLAY_PCT = {
    1: 3.0,
    2: 6.0,
    3: 10.0,
    4: 13.0,
    5: 6.0,
    6: 19.0,
    7: 27.0,
    8: 34.0,
    9: 34.0,
    10: 42.0,
    11: 47.0,
    12: 58.0,
}

ACTIVE_TEXTURES = [1, 3, 4, 6, 7, 9, 12]
SEASONS = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
    "Annual": list(range(1, 13)),
}


def load_static_and_cdfs():
    with nc.Dataset(LIS_INPUT) as ds:
        landmask = ds.variables["LANDMASK"][:].squeeze().astype(int) == 1
        tex = np.argmax(ds.variables["TEXTURE"][:], axis=0) + 1
        vegt = np.argmax(ds.variables["LANDCOVER"][:], axis=0) + 1
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)

    smcwlt_tbl, smcmax_tbl = {}, {}
    with open(SOILPARM_PATH, "r", encoding="utf-8") as fh:
        in_stas = False
        for line in fh:
            if "STAS" in line and "STAS-RUC" not in line:
                in_stas = True
                continue
            if "STAS-RUC" in line:
                break
            if in_stas and line.strip() and line.strip()[0].isdigit():
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) >= 10:
                    tid = int(parts[0])
                    smcmax_tbl[tid] = float(parts[4])
                    smcwlt_tbl[tid] = float(parts[9])

    smcwlt = np.zeros((121, 181), dtype=np.float32)
    smcmax = np.zeros((121, 181), dtype=np.float32)
    for k, v in smcwlt_tbl.items():
        smcwlt[tex == k] = v
        smcmax[tex == k] = smcmax_tbl[k]

    with nc.Dataset(MODEL_CDF_NC) as ds:
        m_x = np.asarray(ds.variables["SoilMoist_xrange"][:], dtype=np.float32)  # (100,1,12,16030)
        m_c = np.asarray(ds.variables["SoilMoist_CDF"][:], dtype=np.float32)
    with nc.Dataset(OBS_CDF_NC) as ds:
        o_x = np.asarray(ds.variables["SoilMoist_xrange"][:], dtype=np.float32)
        o_c = np.asarray(ds.variables["SoilMoist_CDF"][:], dtype=np.float32)

    # EASE2 9 km grid mapping (exact match to read_NASASMAPsm.F90 & script 27)
    r_eq = 6378137.0
    ecc = 0.081819190843
    e2 = ecc * ecc
    phi1 = np.deg2rad(30.0)
    kz = np.cos(phi1) / np.sqrt(1.0 - e2 * np.sin(phi1) ** 2)
    scale_m = 9008.055210146
    r0_ease = (3856 - 1.0) / 2.0
    s0_ease = (1624 - 1.0) / 2.0

    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    sp = np.sin(phi)
    ms = ecc * sp
    q = (1.0 - e2) * ((sp / (1.0 - e2 * sp * sp)) - 0.5 / ecc * np.log((1.0 - ms) / (1.0 + ms)))
    col_ind = r0_ease + (r_eq * kz * lam) / scale_m
    row_ind = s0_ease - ((r_eq * q) / (2.0 * kz)) / scale_m
    ri_ease = np.round(row_ind).astype(int) - 1
    ci_ease = np.round(col_ind).astype(int) - 1

    return {
        "landmask": landmask,
        "tex": tex,
        "vegt": vegt,
        "lat": lat,
        "lon": lon,
        "smcwlt": smcwlt,
        "smcmax": smcmax,
        "m_x": m_x,
        "m_c": m_c,
        "o_x": o_x,
        "o_c": o_c,
        "ri_ease": ri_ease,
        "ci_ease": ci_ease,
    }


def read_daobs(fp: str) -> tuple[np.ndarray, np.ndarray]:
    with open(fp, "rb") as fh:
        _ = np.fromfile(fh, dtype=">i4", count=1)
        r1 = np.fromfile(fh, dtype=">f4", count=21901).reshape(121, 181)
        _ = np.fromfile(fh, dtype=">i4", count=2)
        r2 = np.fromfile(fh, dtype=">f4", count=21901).reshape(121, 181)
    return r1, r2


def find_hist_file(exp_out: str, dt: datetime.date) -> str | None:
    dt_next = dt + datetime.timedelta(days=1)
    ym_next = dt_next.strftime("%Y%m")
    dstr_next = dt_next.strftime("%Y%m%d")
    for ym_dir in (dt.strftime("%Y-%m"), dt_next.strftime("%Y-%m")):
        cand = os.path.join(exp_out, ym_dir, "SURFACEMODEL", ym_next, f"LIS_HIST_{dstr_next}0000.d01.nc")
        if os.path.exists(cand):
            return cand
    return None


def prepare_month_cdf_arrays(static: dict, month_idx_0: int):
    mx = static["m_x"][:, 0, month_idx_0, :].T  # (16030, 100)
    mc = static["m_c"][:, 0, month_idx_0, :].T
    ox = static["o_x"][:, 0, month_idx_0, :].T
    oc = static["o_c"][:, 0, month_idx_0, :].T
    n_g = mx.shape[0]
    g_idx = np.arange(n_g)

    obs_delta = ox[:, 1] - ox[:, 0]
    missing_cdf = (ox[:, 0] < -9000.0) | (mx[:, 0] < -9000.0) | (obs_delta <= 0.0)

    i25_o = np.argmin(np.abs(oc - 0.25), axis=1)
    i75_o = np.argmin(np.abs(oc - 0.75), axis=1)
    iqr_o = ox[g_idx, i75_o] - ox[g_idx, i25_o]

    i25_m = np.argmin(np.abs(mc - 0.25), axis=1)
    i75_m = np.argmin(np.abs(mc - 0.75), axis=1)
    iqr_m = mx[g_idx, i75_m] - mx[g_idx, i25_m]

    bad_iqr = (~missing_cdf) & (
        (iqr_o < 0.05 * (ox[:, -1] - ox[:, 0]))
        | (iqr_m < 0.05 * (mx[:, -1] - mx[:, 0]))
    )
    return mx, mc, ox, oc, obs_delta, missing_cdf, bad_iqr


def apply_cdf_matching_vectorized(v1_land, has1, mx, mc, ox, oc, obs_delta, missing_cdf, bad_iqr):
    """Exact Fortran-faithful LIS_rescale_with_CDF_matching (LIS_dataAssimMod.F90:628-781)."""
    n_g = len(v1_land)
    sc = np.full(n_g, -9999.0, dtype=np.float32)

    m_miss = has1 & missing_cdf
    m_iqr = has1 & bad_iqr
    ok_cdf = has1 & (~missing_cdf) & (~bad_iqr)

    idx_ok = np.where(ok_cdf)[0]
    if len(idx_ok) > 0:
        # Fortran nint(x) for positive x: floor(x + 0.5); negative clipped to 0 anyway
        raw_bin = (v1_land[idx_ok] - ox[idx_ok, 0]) / obs_delta[idx_ok]
        bv = np.where(raw_bin >= 0.0, np.floor(raw_bin + 0.5), np.ceil(raw_bin - 0.5)).astype(int)
        bv = np.clip(bv, 0, 99)
        cval = np.minimum(1.0, oc[idx_ok, bv])
        ge = mc[idx_ok] >= cval[:, None]
        first_i = np.where(ge.any(axis=1), np.argmax(ge, axis=1), 99)
        sc_vals = mx[idx_ok, first_i]
        sc[idx_ok] = sc_vals

    m_gt_max = ok_cdf & (sc > MAX_SM_VALUE)
    m_le_min = ok_cdf & (sc <= MIN_SM_VALUE)
    in_bounds = ok_cdf & (~m_gt_max) & (~m_le_min)
    sc[~in_bounds] = -9999.0

    return sc, m_miss, m_iqr, m_gt_max, m_le_min, in_bounds


G_STATIC = None


def init_worker(static):
    global G_STATIC
    G_STATIC = static


def process_year(year: int) -> dict:
    st = G_STATIC
    landmask = st["landmask"]
    rows, cols = np.where(landmask)
    n_land = len(rows)
    tex_g = st["tex"][rows, cols]
    is_forest = st["vegt"][rows, cols] <= 4
    wlt_g = st["smcwlt"][rows, cols]
    smax_g = st["smcmax"][rows, cols]

    r_min_e, r_max_e = 330, 410
    c_min_e, c_max_e = 1815, 1920
    sub_ri = st["ri_ease"] - r_min_e
    sub_ci = st["ci_ease"] - c_min_e

    # Precompute monthly CDF helper arrays
    cdf_by_month = {m: prepare_month_cdf_arrays(st, m - 1) for m in range(1, 13)}

    # Stage 1 (raw SMAP HDF5) annual counters
    s1 = {
        "year": year,
        "potential_cell_days": 0,
        "rej_missing_swath": 0,
        "rej_vwc_gt_5": 0,
        "rej_qual_flag_bit0": 0,
        "accepted_read_stage_h5": 0,
        "h5_am_valid": 0,
        "h5_pm_fallback_valid": 0,
        "missing_h5_days": 0,
    }

    # AM/PM DAOBS timestamp counters per experiment
    ampm = {
        exp: {"am_06_07_obs": 0, "pm_18_19_obs": 0, "am_06_07_files": 0, "pm_18_19_files": 0}
        for exp in ("DA_NoCDF", "DA_CDF")
    }

    # Per-experiment, per-month, per-pixel arrays for exact maps and texture tables
    # Shape: (12, 121, 181)
    maps = {}
    for exp in ("DA_NoCDF", "DA_CDF"):
        maps[exp] = {
            "r1_valid": np.zeros((12, 121, 181), dtype=np.int32),
            "r2_assim": np.zeros((12, 121, 181), dtype=np.int32),
            "cdf_rej": np.zeros((12, 121, 181), dtype=np.int32),
            "wilt_rej_true": np.zeros((12, 121, 181), dtype=np.int32),
            "other_qc_rej": np.zeros((12, 121, 181), dtype=np.int32),
            "wilt_rej_native_proxy": np.zeros((12, 121, 181), dtype=np.int32),
            "valid_fig02_denom": np.zeros((12, 121, 181), dtype=np.int32),
        }

    # Annual detailed criterion counts per experiment (for Check A.3)
    qc_keys = [
        "r1_read_accepted",
        "rej_cdf_missing_or_zero_delta",
        "rej_cdf_iqr_lt_5pct",
        "rej_cdf_gt_max_045",
        "rej_cdf_le_min_0001",
        "entering_model_qc",
        "rej_rain_daily_proxy",
        "rej_frozen_soil_or_temp_daily_proxy",
        "rej_forest_vegt_le_4",
        "rej_snow_daily_proxy",
        "rej_greenness_gt_09",
        "rej_smcmax_bound_lt_002",
        "rej_smcwlt_bound_lt_002_exact",
        "wilt_cooccurring_with_daily_rain",
        "rej_unassigned_subdaily_meteo",
        "assimilated_r2",
        "exact_cdf_r2_matches",
        "max_cdf_r2_abs_diff",
        "r2_valid_while_native_lt_wlt002",
        "native_proxy_wilt_count",
        "cdf_rej_with_native_lt_wlt002",
    ]
    qc_counts = {exp: {k: 0 for k in qc_keys} for exp in ("DA_NoCDF", "DA_CDF")}
    qc_counts["DA_NoCDF"]["max_cdf_r2_abs_diff"] = 0.0
    qc_counts["DA_CDF"]["max_cdf_r2_abs_diff"] = 0.0

    # Index DAOBS files by date for both experiments
    daobs_by_exp_date = {"DA_NoCDF": {}, "DA_CDF": {}}
    for exp, base_out in (("DA_NoCDF", DA_NOCDF_OUT), ("DA_CDF", DA_CDF_OUT)):
        for m in range(1, 13):
            ym_dash = f"{year}-{m:02d}"
            ym_comp = f"{year}{m:02d}"
            patt = os.path.join(base_out, ym_dash, "DAOBS", ym_comp, "LISDAOBS_*.1gs4r")
            for fp in sorted(glob.glob(patt)):
                bn = os.path.basename(fp)
                ymd = bn.split("_")[1][:8]
                daobs_by_exp_date[exp].setdefault(ymd, []).append(fp)

    d0 = datetime.date(year, 1, 1)
    d1 = datetime.date(year, 12, 31)
    n_days = (d1 - d0).days + 1

    for d_off in range(n_days):
        dt = d0 + datetime.timedelta(days=d_off)
        m = dt.month
        m0 = m - 1
        ymd = dt.strftime("%Y%m%d")

        # --- Stage 1: raw SMAP HDF5 ---
        s1["potential_cell_days"] += n_land
        h5_files = sorted(glob.glob(os.path.join(SMAP_DIR, f"{dt.year}.{dt.month:02d}.{dt.day:02d}", "*.h5")))
        if not h5_files:
            s1["rej_missing_swath"] += n_land
            s1["missing_h5_days"] += 1
        else:
            with h5py.File(h5_files[0], "r") as hf:
                am = hf["Soil_Moisture_Retrieval_Data_AM"]
                pm = hf["Soil_Moisture_Retrieval_Data_PM"]
                sm_am = am["soil_moisture"][r_min_e:r_max_e, c_min_e:c_max_e][sub_ri, sub_ci][rows, cols]
                qf_am = am["retrieval_qual_flag"][r_min_e:r_max_e, c_min_e:c_max_e][sub_ri, sub_ci][rows, cols]
                vwc_am = am["vegetation_water_content"][r_min_e:r_max_e, c_min_e:c_max_e][sub_ri, sub_ci][rows, cols]

                sm_pm = pm["soil_moisture_pm"][r_min_e:r_max_e, c_min_e:c_max_e][sub_ri, sub_ci][rows, cols]
                qf_pm = pm["retrieval_qual_flag_pm"][r_min_e:r_max_e, c_min_e:c_max_e][sub_ri, sub_ci][rows, cols]
                vwc_pm = pm["vegetation_water_content_pm"][r_min_e:r_max_e, c_min_e:c_max_e][sub_ri, sub_ci][rows, cols]

            v_am = (sm_am != -9999.0) & (vwc_am <= 5.0) & ((qf_am & 1) == 0)
            v_pm = (~v_am) & (sm_pm != -9999.0) & (vwc_pm <= 5.0) & ((qf_pm & 1) == 0)
            v_acc = v_am | v_pm
            v_not = ~v_acc
            # Rejection reason when neither pass accepted
            m_vwc = v_not & (((sm_am != -9999.0) & (vwc_am > 5.0)) | ((sm_pm != -9999.0) & (vwc_pm > 5.0)))
            m_qf = v_not & (~m_vwc) & (
                ((sm_am != -9999.0) & ((qf_am & 1) != 0)) | ((sm_pm != -9999.0) & ((qf_pm & 1) != 0))
            )
            m_miss = v_not & (~m_vwc) & (~m_qf)

            s1["h5_am_valid"] += int(v_am.sum())
            s1["h5_pm_fallback_valid"] += int(v_pm.sum())
            s1["accepted_read_stage_h5"] += int(v_acc.sum())
            s1["rej_vwc_gt_5"] += int(m_vwc.sum())
            s1["rej_qual_flag_bit0"] += int(m_qf.sum())
            s1["rej_missing_swath"] += int(m_miss.sum())

        # --- Stage 2 & 3: DAOBS + daily LIS_HIST per experiment ---
        mx, mc, ox, oc, obs_delta, missing_cdf, bad_iqr = cdf_by_month[m]

        for exp, base_out in (("DA_NoCDF", DA_NOCDF_OUT), ("DA_CDF", DA_CDF_OUT)):
            flist = daobs_by_exp_date[exp].get(ymd, [])
            if not flist:
                continue

            # Load daily LIS_HIST for model-QC attribution (rain, freeze, snow, greenness)
            hfp = find_hist_file(base_out, dt)
            has_hist = hfp is not None
            if has_hist:
                with nc.Dataset(hfp) as ds:
                    rainf = np.asarray(ds.variables["Rainf_f_tavg"][:]).squeeze()[rows, cols]
                    stemp = np.asarray(ds.variables["SoilTemp_tavg"][:])
                    if stemp.ndim == 4:
                        stemp = stemp[0]
                    stemp_min = np.min(stemp[:, rows, cols], axis=0)
                    surft = np.asarray(ds.variables["AvgSurfT_tavg"][:]).squeeze()[rows, cols]
                    swe = np.asarray(ds.variables["SWE_tavg"][:]).squeeze()[rows, cols]
                    snowc = np.asarray(ds.variables["Snowcover_tavg"][:]).squeeze()[rows, cols]
                    gfrac = np.asarray(ds.variables["Greenness_tavg"][:]).squeeze()[rows, cols]
            else:
                rainf = np.zeros(n_land, dtype=np.float32)
                stemp_min = np.full(n_land, 300.0, dtype=np.float32)
                surft = np.full(n_land, 300.0, dtype=np.float32)
                swe = np.zeros(n_land, dtype=np.float32)
                snowc = np.zeros(n_land, dtype=np.float32)
                gfrac = np.zeros(n_land, dtype=np.float32)

            m_rain_day = rainf > 3.0e-6
            m_froz_day = (stemp_min <= TKFRZ) | (surft <= TKFRZ)
            m_snow_day = (swe > 0.001) | (snowc > 0.0001)
            m_gfrac_day = gfrac > 0.9

            q = qc_counts[exp]
            mp_e = maps[exp]

            for fp in flist:
                bn = os.path.basename(fp)
                hh = int(bn.split("_")[1][8:10])
                r1, r2 = read_daobs(fp)
                v1 = r1[rows, cols]
                v2 = r2[rows, cols]

                has1 = v1 != -9999.0
                has2 = v2 != -9999.0
                n1 = int(has1.sum())
                n2 = int(has2.sum())
                if n1 == 0:
                    continue

                if hh in (6, 7):
                    ampm[exp]["am_06_07_files"] += 1
                    ampm[exp]["am_06_07_obs"] += n1
                else:
                    ampm[exp]["pm_18_19_files"] += 1
                    ampm[exp]["pm_18_19_obs"] += n1

                q["r1_read_accepted"] += n1
                q["assimilated_r2"] += n2

                if exp == "DA_CDF":
                    sc, m_miss, m_iqr, m_gt_max, m_le_min, in_bounds = apply_cdf_matching_vectorized(
                        v1, has1, mx, mc, ox, oc, obs_delta, missing_cdf, bad_iqr
                    )
                    q["rej_cdf_missing_or_zero_delta"] += int(m_miss.sum())
                    q["rej_cdf_iqr_lt_5pct"] += int(m_iqr.sum())
                    q["rej_cdf_gt_max_045"] += int(m_gt_max.sum())
                    q["rej_cdf_le_min_0001"] += int(m_le_min.sum())
                    m_cdf_rej = m_miss | m_iqr | m_gt_max | m_le_min
                    q["cdf_rej_with_native_lt_wlt002"] += int((m_cdf_rej & (v1 - wlt_g < 0.02)).sum())
                    sm_for_qc = sc
                    entering = in_bounds
                else:
                    m_cdf_rej = np.zeros(n_land, dtype=bool)
                    sm_for_qc = v1
                    entering = has1

                q["entering_model_qc"] += int(entering.sum())

                # Verify exact match between sm_for_qc and v2 wherever assimilated
                m2_chk = has2 & entering
                if m2_chk.any():
                    diffs = np.abs(sm_for_qc[m2_chk] - v2[m2_chk])
                    q["exact_cdf_r2_matches"] += int((diffs < 1e-4).sum())
                    md = float(diffs.max())
                    if md > q["max_cdf_r2_abs_diff"]:
                        q["max_cdf_r2_abs_diff"] = md

                # Native proxy (exact formula from script 02 line 312/324)
                m_nat_proxy = has1 & (~has2) & (v1 - wlt_g < 0.02) & (~is_forest)
                q["native_proxy_wilt_count"] += int(m_nat_proxy.sum())
                q["r2_valid_while_native_lt_wlt002"] += int((has1 & has2 & (v1 - wlt_g < 0.02)).sum())

                # Model-QC rejection attribution among (entering & ~has2):
                # Forest (vegt<=4), porosity bound (smcmax-sm<0.02), and wilting bound (sm-smcwlt<0.02)
                # are exact/deterministic at the overpass (zero temporal-averaging ambiguity), whereas
                # daily LIS_HIST rain/freeze/snow/greenness are 24-h means (using daily rain before
                # smcwlt falsely steals dry-morning wilting rejections on afternoon-shower days, e.g.
                # ~5% in JJA). Therefore evaluate exact deterministic criteria first, then attribute
                # remaining rejections to daily meteorological proxies + sub-daily unassigned, while
                # explicitly logging wilt_cooccurring_with_daily_rain as an upper-bound overlap metric.
                rej_m = entering & (~has2)

                c_for = rej_m & is_forest
                rem = rej_m & (~c_for)
                c_smax = rem & (smax_g - sm_for_qc < 0.02)
                rem = rem & (~c_smax)
                c_wlt = rem & (sm_for_qc - wlt_g < 0.02)
                rem = rem & (~c_wlt)

                c_rain = rem & m_rain_day
                rem = rem & (~c_rain)
                c_froz = rem & m_froz_day
                rem = rem & (~c_froz)
                c_snow = rem & m_snow_day
                rem = rem & (~c_snow)
                c_gfrac = rem & m_gfrac_day
                c_unass = rem & (~c_gfrac)

                q["rej_rain_daily_proxy"] += int(c_rain.sum())
                q["rej_frozen_soil_or_temp_daily_proxy"] += int(c_froz.sum())
                q["rej_forest_vegt_le_4"] += int(c_for.sum())
                q["rej_snow_daily_proxy"] += int(c_snow.sum())
                q["rej_greenness_gt_09"] += int(c_gfrac.sum())
                q["rej_smcmax_bound_lt_002"] += int(c_smax.sum())
                q["rej_smcwlt_bound_lt_002_exact"] += int(c_wlt.sum())
                q["wilt_cooccurring_with_daily_rain"] += int((c_wlt & m_rain_day).sum())
                q["rej_unassigned_subdaily_meteo"] += int(c_unass.sum())

                c_other = c_rain | c_froz | c_for | c_snow | c_gfrac | c_smax | c_unass

                # Accumulate 2D monthly maps
                mp_e["r1_valid"][m0, rows, cols] += has1.astype(np.int32)
                mp_e["r2_assim"][m0, rows, cols] += has2.astype(np.int32)
                mp_e["cdf_rej"][m0, rows, cols] += m_cdf_rej.astype(np.int32)
                mp_e["wilt_rej_true"][m0, rows, cols] += c_wlt.astype(np.int32)
                mp_e["other_qc_rej"][m0, rows, cols] += c_other.astype(np.int32)
                mp_e["wilt_rej_native_proxy"][m0, rows, cols] += m_nat_proxy.astype(np.int32)
                mp_e["valid_fig02_denom"][m0, rows, cols] += (has2 | m_nat_proxy).astype(np.int32)

    return {
        "year": year,
        "s1": s1,
        "ampm": ampm,
        "qc_counts": qc_counts,
        "maps": maps,
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print("SCRIPT 43: Full 2016-2020 SMAP QC & Wilting-Point Rejection Audit")
    print("=" * 80)

    static = load_static_and_cdfs()
    years = [2016, 2017, 2018, 2019, 2020]
    with mp.Pool(processes=5, initializer=init_worker, initargs=(static,)) as pool:
        results = pool.map(process_year, years)

    # Aggregate 2D maps across 2016-2020
    agg_maps = {}
    for exp in ("DA_NoCDF", "DA_CDF"):
        agg_maps[exp] = {}
        for k in results[0]["maps"][exp]:
            agg_maps[exp][k] = sum(r["maps"][exp][k] for r in results)

    # 1. Save full annual audit table (for Check A.3 and Table B.7)
    audit_rows = []
    for r in results:
        yr = r["year"]
        s1 = r["s1"]
        for exp in ("DA_NoCDF", "DA_CDF"):
            q = r["qc_counts"][exp]
            row = {"year": yr, "experiment": exp}
            row.update({k: v for k, v in s1.items() if k != "year"})
            row.update(q)
            row["wilt_rej_pct_of_r1"] = round(100.0 * q["rej_smcwlt_bound_lt_002_exact"] / max(1, q["r1_read_accepted"]), 4)
            row["cdf_rej_total"] = (
                q["rej_cdf_missing_or_zero_delta"]
                + q["rej_cdf_iqr_lt_5pct"]
                + q["rej_cdf_gt_max_045"]
                + q["rej_cdf_le_min_0001"]
            )
            row["cdf_rej_pct_of_r1"] = round(100.0 * row["cdf_rej_total"] / max(1, q["r1_read_accepted"]), 4)
            row["total_model_and_cdf_rej_pct_of_r1"] = round(
                100.0 * (q["r1_read_accepted"] - q["assimilated_r2"]) / max(1, q["r1_read_accepted"]), 4
            )
            row["assimilated_pct_of_r1"] = round(100.0 * q["assimilated_r2"] / max(1, q["r1_read_accepted"]), 4)
            audit_rows.append(row)

    # Add 2016-2020 total rows
    df_audit = pd.DataFrame(audit_rows)
    tot_rows = []
    sum_cols = [c for c in df_audit.columns if c not in ("year", "experiment", "max_cdf_r2_abs_diff",
                                                         "wilt_rej_pct_of_r1", "cdf_rej_pct_of_r1",
                                                         "total_model_and_cdf_rej_pct_of_r1", "assimilated_pct_of_r1")]
    for exp in ("DA_NoCDF", "DA_CDF"):
        sub = df_audit[df_audit["experiment"] == exp]
        tr = {"year": "2016-2020", "experiment": exp}
        for c in sum_cols:
            tr[c] = int(sub[c].sum())
        tr["max_cdf_r2_abs_diff"] = float(sub["max_cdf_r2_abs_diff"].max())
        tr["wilt_rej_pct_of_r1"] = round(100.0 * tr["rej_smcwlt_bound_lt_002_exact"] / max(1, tr["r1_read_accepted"]), 4)
        tr["cdf_rej_pct_of_r1"] = round(100.0 * tr["cdf_rej_total"] / max(1, tr["r1_read_accepted"]), 4)
        tr["total_model_and_cdf_rej_pct_of_r1"] = round(
            100.0 * (tr["r1_read_accepted"] - tr["assimilated_r2"]) / max(1, tr["r1_read_accepted"]), 4
        )
        tr["assimilated_pct_of_r1"] = round(100.0 * tr["assimilated_r2"] / max(1, tr["r1_read_accepted"]), 4)
        tot_rows.append(tr)

    df_audit = pd.concat([df_audit, pd.DataFrame(tot_rows)], ignore_index=True)
    audit_csv = CACHE_DIR / "smap_qc_full_audit_2016_2020.csv"
    df_audit.to_csv(audit_csv, index=False)
    print(f"[OK] Saved full QC audit: {audit_csv}")

    # 2. Save AM/PM pass counts (for Check A.4)
    ampm_rows = []
    for r in results:
        yr = r["year"]
        s1 = r["s1"]
        for exp in ("DA_NoCDF", "DA_CDF"):
            ap = r["ampm"][exp]
            tot_o = ap["am_06_07_obs"] + ap["pm_18_19_obs"]
            ampm_rows.append({
                "year": yr,
                "experiment": exp,
                "h5_am_valid": s1["h5_am_valid"],
                "h5_pm_fallback_valid": s1["h5_pm_fallback_valid"],
                "h5_am_pct": round(100.0 * s1["h5_am_valid"] / max(1, s1["accepted_read_stage_h5"]), 2),
                "h5_pm_pct": round(100.0 * s1["h5_pm_fallback_valid"] / max(1, s1["accepted_read_stage_h5"]), 2),
                "daobs_am_06_07_files": ap["am_06_07_files"],
                "daobs_pm_18_19_files": ap["pm_18_19_files"],
                "daobs_am_06_07_obs": ap["am_06_07_obs"],
                "daobs_pm_18_19_obs": ap["pm_18_19_obs"],
                "daobs_am_pct": round(100.0 * ap["am_06_07_obs"] / max(1, tot_o), 2),
                "daobs_pm_pct": round(100.0 * ap["pm_18_19_obs"] / max(1, tot_o), 2),
            })
    df_ampm = pd.DataFrame(ampm_rows)
    ampm_csv = CACHE_DIR / "smap_am_pm_counts_2016_2020.csv"
    df_ampm.to_csv(ampm_csv, index=False)
    print(f"[OK] Saved AM/PM counts: {ampm_csv}")

    # 3. Build manuscript/data/rejection_by_texture_season.csv (Table B.1)
    #    AND discrepancy audit table (for Check A.1)
    landmask = static["landmask"]
    tex = static["tex"]
    smcwlt = static["smcwlt"]

    b1_rows = []
    disc_rows = []

    texture_groups = [(cat, TEXTURE_NAMES[cat], (tex == cat) & landmask, NOMINAL_CLAY_PCT[cat]) for cat in ACTIVE_TEXTURES]
    texture_groups.append((0, "Domain", landmask, np.nan))

    for exp in ("DA_NoCDF", "DA_CDF"):
        mp_e = agg_maps[exp]
        for s_name, m_list in SEASONS.items():
            m0_idx = [m - 1 for m in m_list]
            r1_s = np.sum(mp_e["r1_valid"][m0_idx], axis=0)
            r2_s = np.sum(mp_e["r2_assim"][m0_idx], axis=0)
            cdf_s = np.sum(mp_e["cdf_rej"][m0_idx], axis=0)
            wlt_s = np.sum(mp_e["wilt_rej_true"][m0_idx], axis=0)
            oth_s = np.sum(mp_e["other_qc_rej"][m0_idx], axis=0)
            prox_s = np.sum(mp_e["wilt_rej_native_proxy"][m0_idx], axis=0)
            f02d_s = np.sum(mp_e["valid_fig02_denom"][m0_idx], axis=0)

            with np.errstate(divide="ignore", invalid="ignore"):
                pix_wlt_true = np.where(r1_s > 0, 100.0 * wlt_s / r1_s, np.nan)
                pix_f02_zero = 100.0 * prox_s / np.maximum(1, f02d_s)  # exact script-02 formula!
                pix_f02_nan = np.where(f02d_s > 0, 100.0 * prox_s / f02d_s, np.nan)

            for tid, tname, tmask, clay_pct in texture_groups:
                n_cells = int(tmask.sum())
                wlt_mean = float(np.mean(smcwlt[tmask]))

                n_r1 = int(r1_s[tmask].sum())
                n_r2 = int(r2_s[tmask].sum())
                n_cdf = int(cdf_s[tmask].sum())
                n_wlt = int(wlt_s[tmask].sum())
                n_oth = int(oth_s[tmask].sum())
                n_enter = n_r1 - n_cdf
                n_tot_rej = n_r1 - n_r2

                # Exact check: n_r2 + n_cdf + n_wlt + n_oth == n_r1
                assert n_r2 + n_cdf + n_wlt + n_oth == n_r1, (exp, s_name, tname)

                wlt_pct_r1 = 100.0 * n_wlt / max(1, n_r1)
                wlt_pct_enter = 100.0 * n_wlt / max(1, n_enter)
                cdf_pct_r1 = 100.0 * n_cdf / max(1, n_r1)
                oth_pct_r1 = 100.0 * n_oth / max(1, n_r1)
                tot_rej_pct_r1 = 100.0 * n_tot_rej / max(1, n_r1)
                assim_pct_r1 = 100.0 * n_r2 / max(1, n_r1)

                b1_rows.append({
                    "experiment": exp,
                    "season": s_name,
                    "soil_id": tid,
                    "texture": tname,
                    "n_cells": n_cells,
                    "clay_pct": round(clay_pct, 1) if np.isfinite(clay_pct) else np.nan,
                    "smcwlt_m3m3": round(wlt_mean, 4),
                    "n_obs_read_valid": n_r1,
                    "n_obs_cdf_rejected": n_cdf,
                    "n_obs_entering_model_qc": n_enter,
                    "n_obs_wilt_rejected": n_wlt,
                    "n_obs_other_qc_rejected": n_oth,
                    "n_obs_assimilated": n_r2,
                    "wilt_rejection_pct": round(wlt_pct_r1, 2),
                    "wilt_rejection_pct_of_post_cdf": round(wlt_pct_enter, 2),
                    "cdf_rejection_pct": round(cdf_pct_r1, 2),
                    "other_qc_rejection_pct": round(oth_pct_r1, 2),
                    "total_rejection_pct": round(tot_rej_pct_r1, 2),
                    "assimilated_pct": round(assim_pct_r1, 2),
                    "wilt_rejection_pixel_mean_pct": round(float(np.nanmean(pix_wlt_true[tmask])), 2),
                })

                # Discrepancy audit row
                n_prox = int(prox_s[tmask].sum())
                n_f02d = int(f02d_s[tmask].sum())
                disc_rows.append({
                    "experiment": exp,
                    "season": s_name,
                    "texture": tname,
                    "n_cells": n_cells,
                    "n_cells_zero_fig02_denom": int((f02d_s[tmask] == 0).sum()),
                    "true_wilt_obs_weighted_pct": round(wlt_pct_r1, 2),
                    "true_wilt_post_cdf_pct": round(wlt_pct_enter, 2),
                    "true_wilt_pixel_mean_pct": round(float(np.nanmean(pix_wlt_true[tmask])), 2),
                    "cdf_rej_obs_weighted_pct": round(cdf_pct_r1, 2),
                    "fig02_native_proxy_obs_weighted_pct": round(100.0 * n_prox / max(1, n_f02d), 2),
                    "fig02_script02_pixel_mean_zero_filled_pct": round(float(np.nanmean(pix_f02_zero[tmask])), 2),
                    "fig02_native_proxy_pixel_mean_valid_only_pct": round(float(np.nanmean(pix_f02_nan[tmask])), 2),
                    "fig02_dropped_obs_count": n_r1 - n_f02d,
                    "fig02_dropped_obs_pct_of_r1": round(100.0 * (n_r1 - n_f02d) / max(1, n_r1), 2),
                })

    df_b1 = pd.DataFrame(b1_rows)
    out_b1 = MANUSCRIPT_DATA_DIR / "rejection_by_texture_season.csv"
    df_b1.to_csv(out_b1, index=False)
    print(f"[OK] Saved Table B.1: {out_b1} ({df_b1.shape})")

    df_disc = pd.DataFrame(disc_rows)
    out_disc = CACHE_DIR / "smap_cdf_discrepancy_audit_2016_2020.csv"
    df_disc.to_csv(out_disc, index=False)
    print(f"[OK] Saved discrepancy audit: {out_disc}")

    # 4. Save 2D monthly maps (for Figure 2)
    out_npz = CACHE_DIR / "smap_rejection_maps_2016_2020.npz"
    save_dict = {
        "lat": static["lat"],
        "lon": static["lon"],
        "landmask": static["landmask"],
        "tex": static["tex"],
        "smcwlt": static["smcwlt"],
    }
    for exp in ("DA_NoCDF", "DA_CDF"):
        prefix = exp.lower()
        for k, arr in agg_maps[exp].items():
            save_dict[f"{prefix}_{k}"] = arr
    np.savez_compressed(out_npz, **save_dict)
    print(f"[OK] Saved 2D rejection maps: {out_npz}")

    # Quick console summary
    print("\n--- SUMMARY: JJA & MAM WILTING-POINT REJECTION (2016-2020) ---")
    sub_sum = df_disc[(df_disc["season"].isin(["MAM", "JJA", "Annual"])) & (df_disc["texture"].isin(["Domain", "Loam"]))]
    print(sub_sum[["experiment", "season", "texture", "true_wilt_obs_weighted_pct", "cdf_rej_obs_weighted_pct",
                   "fig02_script02_pixel_mean_zero_filled_pct", "fig02_dropped_obs_pct_of_r1"]].to_string(index=False))
    print(f"\n[DONE] Completed in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
