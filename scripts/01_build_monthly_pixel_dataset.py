#!/usr/bin/env python3
"""
Build monthly pixel-level dataset (2016-2020) from Noah-MP/EnKF simulation outputs.

Description:
    Aggregates daily Noah-MP surface model outputs (four-layer soil moisture,
    evapotranspiration, surface runoff, and baseflow) and EnKF analysis
    increments across 2016-2020 for Open-Loop (OPL), DA-NoCDF, and corrected
    DA-CDF directly from NOAHMP_ROOT into a compact Parquet cache.
Inputs:
    inputs.lis_input, inputs.opl_2016_2020, inputs.da_nocdf_2016_2020,
    inputs.da_cdf_2016_2020 via configs/paths.yaml.
Outputs:
    results/caches/monthly_pixel_dataset_2016_2020.parquet.
Usage:
    python scripts/01_build_monthly_pixel_dataset.py
Dependencies:
    numpy, pandas, pyarrow, netCDF4; internal module smap_da_limits.paths.
Provenance:
    Adapted from the NoahMP_Morocco simulation repository
    (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-12    Last modified: 2026-12-12
"""

from __future__ import annotations

import calendar
import datetime
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
LIS_INPUT = str(PATHS.input_key("lis_input"))
EXP_DIRS = {
    "OPL": str(PATHS.input_key("opl_2016_2020") / "output"),
    "DA_NoCDF": str(PATHS.input_key("da_nocdf_2016_2020") / "output"),
    "DA_CDF": str(PATHS.input_key("da_cdf_2016_2020") / "output"),
}
OUT_PARQUET = str(PATHS.out_key("caches", mkdir=True) / "monthly_pixel_dataset_2016_2020.parquet")


def _find_hist_file(exp_out: str, dt_day: datetime.date) -> str | None:
    dt_next = dt_day + datetime.timedelta(days=1)
    ym_day = dt_day.strftime("%Y-%m")
    ym_next_dash = dt_next.strftime("%Y-%m")
    ym_next = dt_next.strftime("%Y%m")
    dstr = dt_next.strftime("%Y%m%d")
    for ym_folder in (ym_day, ym_next_dash):
        cand = os.path.join(exp_out, ym_folder, "SURFACEMODEL", ym_next, f"LIS_HIST_{dstr}0000.d01.nc")
        if os.path.exists(cand):
            return cand
    return None


def _process_month(args: tuple[int, int, np.ndarray, np.ndarray]) -> pd.DataFrame:
    year, month, land_rows, land_cols = args
    n_land = len(land_rows)
    n_days = calendar.monthrange(year, month)[1]
    ym_dash = f"{year}-{month:02d}"
    ym_comp = f"{year}{month:02d}"

    cols: dict[str, np.ndarray] = {
        "year": np.full(n_land, year, dtype=np.int16),
        "month": np.full(n_land, month, dtype=np.int8),
        "north_south": land_rows.astype(np.int16),
        "east_west": land_cols.astype(np.int16),
    }

    for exp, exp_out in EXP_DIRS.items():
        smc_sum = np.zeros((4, n_land), dtype=np.float64)
        evap_sum = np.zeros(n_land, dtype=np.float64)
        qs_sum = np.zeros(n_land, dtype=np.float64)
        qsb_sum = np.zeros(n_land, dtype=np.float64)
        cnt = 0

        for day in range(1, n_days + 1):
            fp = _find_hist_file(exp_out, datetime.date(year, month, day))
            if fp is None:
                continue
            with nc.Dataset(fp) as ds:
                sm = np.asarray(ds.variables["SoilMoist_tavg"][:])
                if sm.ndim == 4:
                    sm = sm[0]
                for k in range(4):
                    smc_sum[k] += sm[k, land_rows, land_cols]
                evap = np.asarray(ds.variables["Evap_tavg"][:]).squeeze()
                qs = np.asarray(ds.variables["Qs_tavg"][:]).squeeze()
                qsb = np.asarray(ds.variables["Qsb_tavg"][:]).squeeze()
                evap_sum += evap[land_rows, land_cols] * 86400.0
                qs_sum += qs[land_rows, land_cols] * 86400.0
                qsb_sum += qsb[land_rows, land_cols] * 86400.0
                cnt += 1

        denom = float(cnt) if cnt > 0 else np.nan
        for k in range(4):
            cols[f"SMC_L{k+1}_{exp}"] = (smc_sum[k] / denom).astype(np.float32)
        cols[f"Evap_tavg_{exp}"] = evap_sum.astype(np.float32)
        cols[f"Qs_tavg_{exp}"] = qs_sum.astype(np.float32)
        cols[f"Qsb_tavg_{exp}"] = qsb_sum.astype(np.float32)

        if exp in ("DA_NoCDF", "DA_CDF"):
            inc_sum = np.zeros((4, n_land), dtype=np.float64)
            patt = os.path.join(exp_out, ym_dash, "EnKF", ym_comp, "LIS_DA_EnKF_*_incr*.nc")
            for fp in sorted(glob.glob(patt)):
                with nc.Dataset(fp) as ds:
                    for k in range(4):
                        vname = f"anlys_incr_Soil Moisture Layer {k+1}_01"
                        if vname in ds.variables:
                            arr = np.asarray(ds.variables[vname][:])[land_rows, land_cols]
                            valid = np.isfinite(arr) & (arr != -9999.0) & (np.abs(arr) < 10.0)
                            inc_sum[k] += np.where(valid, arr, 0.0)
            for k in range(4):
                cols[f"increment_SMC_L{k+1}_{exp}"] = inc_sum[k].astype(np.float32)

    return pd.DataFrame(cols)


def main() -> None:
    if os.path.exists(OUT_PARQUET):
        print(f"[INFO] Cache already exists: {OUT_PARQUET}")
        return

    with nc.Dataset(LIS_INPUT) as ds:
        landmask = np.asarray(ds.variables["LANDMASK"][:]).squeeze() > 0.5
    land_rows, land_cols = np.where(landmask)

    tasks = [(y, m, land_rows, land_cols) for y in range(2016, 2021) for m in range(1, 13)]
    n_workers = min(12, os.cpu_count() or 4)
    print(f"[INFO] Aggregating 60 months across {len(land_rows)} land cells using {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        dfs = list(ex.map(_process_month, tasks))

    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_parquet(OUT_PARQUET, index=False)
    print(f"[OK] Saved monthly pixel dataset: {OUT_PARQUET} (shape={df_all.shape})")


if __name__ == "__main__":
    main()
