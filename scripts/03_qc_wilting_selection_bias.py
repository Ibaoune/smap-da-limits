#!/usr/bin/env python3
"""
Quantify wilting-point QC observation selection bias and summer soil moisture response.

Description:
    Compares monthly (SMAP - OL) innovations computed with uncensored SMAP
    retrievals versus QC-accepted retrievals across soil textures, and crosses
    summer (JJA) surface soil moisture anomalies (DA-NoCDF - OL) with
    wilting-point censorship classes and FAO GMIA irrigation fraction.
Inputs:
    inputs.lis_input, inputs.gmia_asc, inputs.opl_2016_2020,
    inputs.da_nocdf_2016_2020 via configs/paths.yaml; caches from script 02 in
    results/caches/.
Outputs:
    results/drydown_and_qc/qc_selection_bias_summary.csv.
Usage:
    python scripts/03_qc_wilting_selection_bias.py
Dependencies:
    numpy, pandas, scipy, netCDF4; internal module smap_da_limits.paths.
Provenance:
    Adapted from the NoahMP_Morocco simulation repository
    (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-12    Last modified: 2026-12-12
"""

from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
LIS_INPUT = str(PATHS.input_key("lis_input"))
GMIA_PATH = str(PATHS.input_key("gmia_asc"))
OPL_OUT = str(PATHS.input_key("opl_2016_2020") / "output")
DA_NOCDF_OUT = str(PATHS.input_key("da_nocdf_2016_2020") / "output")

CACHE_FILE = str(PATHS.out_key("caches") / "daily_cache_uncensored_2016_2020.npz")
CENSOR_CACHE = str(PATHS.out_key("caches") / "censorship_budget_2016_2020.npz")
OUT_CSV = str(PATHS.out_key("drydown_and_qc", mkdir=True) / "qc_selection_bias_summary.csv")

TEXTURE_NAMES = {
    1: "Sand", 2: "Loamy Sand", 3: "Sandy Loam", 4: "Silt Loam", 5: "Silt",
    6: "Loam", 7: "Sandy Clay Loam", 8: "Silty Clay Loam", 9: "Clay Loam",
    10: "Sandy Clay", 11: "Silty Clay", 12: "Clay",
}


def load_gmia_grid(target_lat: np.ndarray, target_lon: np.ndarray, landmask: np.ndarray) -> np.ndarray:
    with open(GMIA_PATH, "r", encoding="utf-8") as fh:
        header = {}
        for _ in range(6):
            parts = fh.readline().split()
            header[parts[0].lower()] = float(parts[1])
    ncols = int(header["ncols"])
    nrows = int(header["nrows"])
    xll = header["xllcorner"]
    yll = header["yllcorner"]
    cs = header["cellsize"]

    gmia_lats = yll + cs * np.arange(nrows)[::-1]
    gmia_lons = xll + cs * np.arange(ncols)
    lat_min, lat_max = target_lat.min() - 0.2, target_lat.max() + 0.2
    lon_min, lon_max = target_lon.min() - 0.2, target_lon.max() + 0.2
    r_idx = np.where((gmia_lats >= lat_min) & (gmia_lats <= lat_max))[0]
    c_idx = np.where((gmia_lons >= lon_min) & (gmia_lons <= lon_max))[0]

    bin_path = GMIA_PATH.replace(".asc", ".bin")
    if os.path.exists(bin_path):
        gmia_full = np.fromfile(bin_path, dtype=np.float32).reshape(nrows, ncols)
    else:
        gmia_full = np.loadtxt(GMIA_PATH, skiprows=6)

    gmia_sub = gmia_full[r_idx[0]:r_idx[-1] + 1, c_idx[0]:c_idx[-1] + 1].copy()
    sub_lats = gmia_lats[r_idx[0]:r_idx[-1] + 1]
    sub_lons = gmia_lons[c_idx[0]:c_idx[-1] + 1]
    gmia_sub[gmia_sub < 0] = 0.0

    interp = RegularGridInterpolator(
        (sub_lats[::-1], sub_lons), gmia_sub[::-1, :], bounds_error=False, fill_value=0.0
    )
    pts = np.vstack([target_lat.ravel(), target_lon.ravel()]).T
    gmia_5km = interp(pts).reshape(target_lat.shape)
    gmia_5km[landmask == 0] = 0.0
    return gmia_5km


def _find_hist(exp_out: str, dt_day: datetime.date) -> str | None:
    dt_next = dt_day + datetime.timedelta(days=1)
    ym_next = dt_next.strftime("%Y%m")
    dstr = dt_next.strftime("%Y%m%d")
    for ym_dir in (dt_day.strftime("%Y-%m"), dt_next.strftime("%Y-%m")):
        cand = os.path.join(exp_out, ym_dir, "SURFACEMODEL", ym_next, f"LIS_HIST_{dstr}0000.d01.nc")
        if os.path.exists(cand):
            return cand
    return None


def compute_jja_mean_ssm(exp_out: str, dates_list: list[datetime.date]) -> np.ndarray:
    acc = np.zeros((121, 181), dtype=np.float64)
    cnt = np.zeros((121, 181), dtype=np.int32)
    for dt in dates_list:
        if dt.month not in (6, 7, 8):
            continue
        fp = _find_hist(exp_out, dt)
        if fp is None:
            continue
        with nc.Dataset(fp) as ds:
            sm = np.asarray(ds.variables["SoilMoist_tavg"][:])
            if sm.ndim == 4:
                sm = sm[0]
            s0 = sm[0]
            valid = np.isfinite(s0) & (s0 > -900.0)
            acc[valid] += s0[valid]
            cnt[valid] += 1
    out = np.full((121, 181), np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = acc[ok] / cnt[ok]
    return out


def main() -> None:
    with nc.Dataset(LIS_INPUT) as ds:
        landmask = ds.variables["LANDMASK"][:].squeeze().astype(int)
        texture = ds.variables["TEXTURE"][:]
        lat = ds.variables["lat"][:]
        lon = ds.variables["lon"][:]

    soiltype = np.argmax(texture, axis=0) + 1
    mask_land = landmask == 1
    gmia_5km = load_gmia_grid(lat, lon, landmask)

    data_cache = np.load(CACHE_FILE)
    ol_daily = data_cache["ol_daily"]
    smap_cens = data_cache["smap_censored_daily"]
    smap_uncens = data_cache["smap_uncensored_daily"]
    dates_list = [datetime.date.fromisoformat(str(d)) for d in data_cache["dates_str"]]
    months_arr = np.array([d.month for d in dates_list])

    monthly_comp_rows = []
    for m in range(1, 13):
        idx_m = np.where(months_arr == m)[0]
        o_uncens_m = smap_uncens[idx_m]
        o_cens_m = smap_cens[idx_m]
        f_ol_m = ol_daily[idx_m]

        valid_uncens = np.isfinite(o_uncens_m) & np.isfinite(f_ol_m) & (f_ol_m > 0)
        valid_cens = np.isfinite(o_cens_m) & np.isfinite(f_ol_m) & (f_ol_m > 0)

        inn_uncens_all = (o_uncens_m - f_ol_m)[valid_uncens]
        inn_cens_all = (o_cens_m - f_ol_m)[valid_cens]

        m_uncens = float(np.mean(inn_uncens_all)) if len(inn_uncens_all) > 0 else np.nan
        m_cens = float(np.mean(inn_cens_all)) if len(inn_cens_all) > 0 else np.nan

        monthly_comp_rows.append({
            "month": m,
            "soil_class": "Domaine Entier",
            "n_obs_uncens": len(inn_uncens_all),
            "n_obs_accepted": len(inn_cens_all),
            "mean_smap_uncens_minus_ol": round(m_uncens, 4),
            "mean_smap_accepted_minus_ol": round(m_cens, 4),
            "selection_bias_accepted_minus_uncens": round(m_cens - m_uncens, 4),
        })

        for st in [3, 6, 7, 9, 12]:
            mask_st = (soiltype == st) & mask_land
            v_u_st = valid_uncens[:, mask_st]
            v_c_st = valid_cens[:, mask_st]
            inn_u_st = (o_uncens_m[:, mask_st] - f_ol_m[:, mask_st])[v_u_st]
            inn_c_st = (o_cens_m[:, mask_st] - f_ol_m[:, mask_st])[v_c_st]
            mu_st = float(np.mean(inn_u_st)) if len(inn_u_st) > 0 else np.nan
            mc_st = float(np.mean(inn_c_st)) if len(inn_c_st) > 0 else np.nan
            monthly_comp_rows.append({
                "month": m,
                "soil_class": TEXTURE_NAMES[st],
                "n_obs_uncens": len(inn_u_st),
                "n_obs_accepted": len(inn_c_st),
                "mean_smap_uncens_minus_ol": round(mu_st, 4),
                "mean_smap_accepted_minus_ol": round(mc_st, 4),
                "selection_bias_accepted_minus_uncens": round(mc_st - mu_st, 4),
            })

    df_monthly = pd.DataFrame(monthly_comp_rows)

    print("[INFO] Computing JJA mean surface soil moisture for DA-NoCDF and OL from NOAHMP_ROOT...")
    jja_ssm_da = compute_jja_mean_ssm(DA_NOCDF_OUT, dates_list)
    jja_ssm_ol = compute_jja_mean_ssm(OPL_OUT, dates_list)
    jja_delta_theta1 = jja_ssm_da - jja_ssm_ol

    data_censor = np.load(CENSOR_CACHE)
    nocdf_rej = data_censor["nocdf_wilt_rej_monthly"]
    nocdf_val = data_censor["nocdf_valid_monthly"]

    jja_rej = np.sum(nocdf_rej[5:8], axis=0)
    jja_val = np.sum(nocdf_val[5:8], axis=0)
    cens_rate_jja = np.zeros((121, 181), dtype=float)
    v_cens = (jja_val > 0) & mask_land
    cens_rate_jja[v_cens] = (jja_rej[v_cens] / jja_val[v_cens]) * 100.0

    cens_vals_land = cens_rate_jja[mask_land]
    q_bins = np.percentile(cens_vals_land[cens_vals_land > 0], [0, 25, 50, 75, 100])
    classes_censor = [
        ("Taux = 0%", cens_vals_land == 0.0),
        (f"1\u2013{q_bins[1]:.0f}%", (cens_vals_land > 0.0) & (cens_vals_land <= q_bins[1])),
        (f"{q_bins[1]:.0f}\u2013{q_bins[2]:.0f}%", (cens_vals_land > q_bins[1]) & (cens_vals_land <= q_bins[2])),
        (f"{q_bins[2]:.0f}\u2013{q_bins[3]:.0f}%", (cens_vals_land > q_bins[2]) & (cens_vals_land <= q_bins[3])),
        (f">{q_bins[3]:.0f}%", (cens_vals_land > q_bins[3])),
    ]

    irrig_land = gmia_5km[mask_land]
    delta_theta_land = jja_delta_theta1[mask_land]

    cross_rows = []
    for c_name, mask_q in classes_censor:
        d_q_all = delta_theta_land[mask_q]
        mask_rainfed = mask_q & (irrig_land < 1.0)
        d_q_rainfed = delta_theta_land[mask_rainfed]
        mask_irrig = mask_q & (irrig_land >= 1.0)
        d_q_irrig = delta_theta_land[mask_irrig]
        cross_rows.append({
            "censorship_class": c_name,
            "n_pixels_total": int(mask_q.sum()),
            "mean_delta_theta1_all": round(float(np.mean(d_q_all)), 5),
            "n_pixels_rainfed": int(mask_rainfed.sum()),
            "mean_delta_theta1_rainfed": round(float(np.mean(d_q_rainfed)), 5) if len(d_q_rainfed) > 0 else np.nan,
            "n_pixels_irrigated": int(mask_irrig.sum()),
            "mean_delta_theta1_irrigated": round(float(np.mean(d_q_irrig)), 5) if len(d_q_irrig) > 0 else np.nan,
        })

    df_cross = pd.DataFrame(cross_rows)
    with open(OUT_CSV, "w", encoding="utf-8") as fh:
        fh.write("# PART_A: MONTHLY SELECTION BIAS (O_accepted - OL) vs (O_uncensored - OL)\n")
        df_monthly.to_csv(fh, index=False)
        fh.write("\n# PART_B: SUMMER (JJA) DELTA THETA 1 (DA - OL) BY CENSORSHIP CLASS AND IRRIGATION\n")
        df_cross.to_csv(fh, index=False)
    print(f"[OK] Saved selection bias summary: {OUT_CSV}")


if __name__ == "__main__":
    main()
