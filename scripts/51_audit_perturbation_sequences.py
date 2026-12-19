#!/usr/bin/env python3
"""
Audit perturbation RNG/AR(1) state pairing and ensemble-mean precipitation invariance (Step 1 - Part C).

Description:
    First verifies the Fortran big-endian unformatted record structure of LIS_DAPERT_*.bin
    against gmaopert_Mod.F90 (gmaopert_writerestart / gmaopert_readrestart).
    Then compares forcing and state perturbation states (ntrmdt and 35-int rseed) across
    all 320,600 (cell x member) pairs at every available DAPERT date for:
      - C1: ENS_OPL vs DA_nocdf (2017, 2018) and DA_cdf vs DA_nocdf (2016-2020, 60 months)
      - C2: ENS_corr vs DA_nocdf, DA_corr vs DA_nocdf, ENS_corr vs DA_corr (2018),
            and DA_nocdf_nowilt vs DA_nocdf (2017, 2018)
      - C3: Independent cell-by-cell daily TotalPrecip_tavg verification across the same pairs
      - C4: Chunking and 23:45 vs 00:00 restart timestamp shift diagnostics.
Inputs:
    configs/paths.yaml -> NOAHMP_ROOT (read-only): DAPERT binaries and LIS_HIST daily NetCDFs.
Outputs:
    manuscript/data/step1/perturbation_pairing.csv
    results/caches/step1_partC_audit.json
Usage:
    python scripts/51_audit_perturbation_sequences.py
Dependencies:
    numpy, pandas, netCDF4; Python standard library; internal module smap_da_limits.paths.
Author: M. El Aabaribaoune (@um6p)
Created: 2026-12-19    Last modified: 2026-12-19
"""

from __future__ import annotations

import glob
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
NOAHMP = PATHS.noahmp_root
NM = PATHS.northmor_in
STEP1_DIR = PATHS.repo_root / "manuscript" / "data" / "step1"
STEP1_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches", mkdir=True)

N_CELLS = 16030
N_ENS = 20
N_TILES = N_CELLS * N_ENS  # 320,600
REC_BYTES = N_TILES * 4    # 1,282,400 bytes
NRANDSEED = 35
N_FORC = 2
N_STATE = 4
N_OBS = 1


def inspect_dapert_structure(path: Path) -> tuple[int, list[int]]:
    """Verify big-endian Fortran unformatted record framing and return (n_records, sizes)."""
    sizes = []
    with path.open("rb") as fh:
        while True:
            hdr = fh.read(4)
            if not hdr:
                break
            n = struct.unpack(">I", hdr)[0]
            fh.seek(n, 1)
            trl_b = fh.read(4)
            if len(trl_b) != 4:
                raise RuntimeError(f"Truncated trailer in {path}")
            trl = struct.unpack(">I", trl_b)[0]
            if n != trl:
                raise RuntimeError(f"Record marker mismatch in {path}: {n} != {trl}")
            sizes.append(n)
    return len(sizes), sizes


def read_dapert_blocks(path: Path) -> dict[str, Any]:
    """
    Read forcing, optional state, and optional obs perturbation blocks from LIS_DAPERT_*.bin.

    Record layout verified from src/lisf/lis/dataassim/perturb/gmaopert/gmaopert_Mod.F90:1848-2002:
      - 112 records (DA with forcing+state+obs):
          [0..1]   forcing ntrmdt (>f4, 2 vars: SWdown, Rainf)
          [2..36]  forcing rseed  (>i4, 35 ints)
          [37..40] state ntrmdt   (>f4, 4 soil layers)
          [41..75] state rseed    (>i4, 35 ints)
          [76]     obs ntrmdt     (>f4, 1 SMAP var)
          [77..111] obs rseed     (>i4, 35 ints)
      - 76 records (ENS with forcing+state, n_da=0):
          [0..36]  forcing, [37..75] state
      - 37 records (ENS_corr forcing only, state='none', n_da=0):
          [0..36]  forcing
      - 73 records (DA_corr forcing+obs, state='none', n_da=1):
          [0..36]  forcing, [37..72] obs
    """
    n_rec, sizes = inspect_dapert_structure(path)
    if any(s != REC_BYTES for s in sizes):
        raise RuntimeError(f"Unexpected record size in {path}: {set(sizes)} (expected {REC_BYTES})")
    if n_rec not in (37, 73, 76, 112):
        raise RuntimeError(f"Unexpected record count {n_rec} in {path}")

    stride = REC_BYTES + 8
    raw = np.fromfile(path, dtype=np.uint8)
    assert raw.size == n_rec * stride, f"File size mismatch in {path}"
    view = raw.reshape(n_rec, stride)[:, 4:-4]  # strip 4-byte leading & trailing markers

    def as_f32(start: int, count: int) -> np.ndarray:
        return np.frombuffer(view[start:start + count].tobytes(), dtype=">f4").reshape(count, N_TILES)

    def as_i32(start: int, count: int) -> np.ndarray:
        return np.frombuffer(view[start:start + count].tobytes(), dtype=">i4").reshape(count, N_TILES)

    out: dict[str, Any] = {
        "n_records": n_rec,
        "forc_ntrmdt": as_f32(0, N_FORC),
        "forc_rseed": as_i32(N_FORC, NRANDSEED),
        "state_ntrmdt": None,
        "state_rseed": None,
        "obs_ntrmdt": None,
        "obs_rseed": None,
    }
    if n_rec in (76, 112):
        out["state_ntrmdt"] = as_f32(37, N_STATE)
        out["state_rseed"] = as_i32(41, NRANDSEED)
        if n_rec == 112:
            out["obs_ntrmdt"] = as_f32(76, N_OBS)
            out["obs_rseed"] = as_i32(77, NRANDSEED)
    elif n_rec == 73:
        out["obs_ntrmdt"] = as_f32(37, N_OBS)
        out["obs_rseed"] = as_i32(38, NRANDSEED)
    return out


def index_dapert_files(run_dir: Path, is_monthly_prod: bool = False) -> dict[str, Path]:
    """Return {YYYYMMDDHHMM: Path} for all LIS_DAPERT_*.bin files in a run."""
    files: dict[str, Path] = {}
    if is_monthly_prod:
        patterns = [
            str(run_dir / "restarts" / "pert" / "LIS_DAPERT_*.bin"),
            str(run_dir / "output" / "*" / "DAPERT" / "*" / "LIS_DAPERT_*.bin"),
        ]
    else:
        patterns = [
            str(run_dir / "output" / "DAPERT" / "*" / "LIS_DAPERT_*.bin"),
        ]
    for pat in patterns:
        for fp in sorted(glob.glob(pat)):
            p = Path(fp)
            ts = p.name.split("LIS_DAPERT_")[1].split(".")[0]
            # Prefer restarts/pert if duplicate 0000 exists
            if ts not in files:
                files[ts] = p
    return files


def compare_two_dapert(pa: Path, pb: Path, check_state: bool = True, check_obs: bool = False) -> dict[str, Any]:
    da = read_dapert_blocks(pa)
    db = read_dapert_blocks(pb)

    f_nt_eq = np.all(da["forc_ntrmdt"] == db["forc_ntrmdt"], axis=0)
    f_rs_eq = np.all(da["forc_rseed"] == db["forc_rseed"], axis=0)
    f_both_eq = f_nt_eq & f_rs_eq
    f_nt_max = float(np.max(np.abs(da["forc_ntrmdt"].astype(np.float64) - db["forc_ntrmdt"].astype(np.float64))))

    res = {
        "n_rec_a": da["n_records"],
        "n_rec_b": db["n_records"],
        "forc_ntrmdt_pct_exact": float(100.0 * np.mean(f_nt_eq)),
        "forc_rseed_pct_exact": float(100.0 * np.mean(f_rs_eq)),
        "forc_both_pct_exact": float(100.0 * np.mean(f_both_eq)),
        "forc_ntrmdt_max_abs_diff": f_nt_max,
        "state_ntrmdt_pct_exact": np.nan,
        "state_rseed_pct_exact": np.nan,
        "state_both_pct_exact": np.nan,
        "state_ntrmdt_max_abs_diff": np.nan,
        "obs_both_pct_exact": np.nan,
    }
    if check_state and da["state_ntrmdt"] is not None and db["state_ntrmdt"] is not None:
        s_nt_eq = np.all(da["state_ntrmdt"] == db["state_ntrmdt"], axis=0)
        s_rs_eq = np.all(da["state_rseed"] == db["state_rseed"], axis=0)
        s_both_eq = s_nt_eq & s_rs_eq
        s_nt_max = float(np.max(np.abs(da["state_ntrmdt"].astype(np.float64) - db["state_ntrmdt"].astype(np.float64))))
        res["state_ntrmdt_pct_exact"] = float(100.0 * np.mean(s_nt_eq))
        res["state_rseed_pct_exact"] = float(100.0 * np.mean(s_rs_eq))
        res["state_both_pct_exact"] = float(100.0 * np.mean(s_both_eq))
        res["state_ntrmdt_max_abs_diff"] = s_nt_max
    if check_obs and da["obs_ntrmdt"] is not None and db["obs_ntrmdt"] is not None:
        o_nt_eq = np.all(da["obs_ntrmdt"] == db["obs_ntrmdt"], axis=0)
        o_rs_eq = np.all(da["obs_rseed"] == db["obs_rseed"], axis=0)
        res["obs_both_pct_exact"] = float(100.0 * np.mean(o_nt_eq & o_rs_eq))
    return res


def index_hist_files(run_dir: Path, is_monthly_prod: bool = False, years: list[int] | None = None) -> dict[str, Path]:
    """Return {YYYYMMDD: Path} for daily LIS_HIST_YYYYMMDD0000.d01.nc files."""
    files: dict[str, Path] = {}
    if is_monthly_prod:
        pats = [str(run_dir / "output" / f"{y}-*" / "SURFACEMODEL" / "*" / "LIS_HIST_*.nc") for y in (years or [2016, 2017, 2018, 2019, 2020])]
    else:
        pats = [str(run_dir / "output" / "SURFACEMODEL" / "*" / "LIS_HIST_*.nc")]
    for pat in pats:
        for fp in sorted(glob.glob(pat)):
            p = Path(fp)
            ts = p.name.split("LIS_HIST_")[1].split(".")[0]
            if len(ts) >= 8:
                ymd = ts[:8]
                # For 2016-2020 monthly runs, skip any duplicate end-of-month file if already present
                if ymd not in files:
                    files[ymd] = p
    return files


def compare_daily_precip(
    pair_name: str,
    files_a: dict[str, Path],
    files_b: dict[str, Path],
    date_min: str,
    date_max: str,
) -> dict[str, Any]:
    """C3: Cell-by-cell daily TotalPrecip_tavg comparison across all common dates."""
    common_dates = sorted(d for d in (set(files_a) & set(files_b)) if date_min <= d <= date_max)
    max_abs_kgm2s = 0.0
    max_abs_mmday = 0.0
    n_days_diff_exact = 0
    n_days_diff_gt_1e5_mm = 0
    total_cells_diff_exact = 0
    total_cells_diff_gt_1e5_mm = 0
    first_diff_date = None
    first_diff_gt_1e5_date = None
    monthly_max_mm: dict[str, float] = {}
    sum_mean_a_mm = 0.0
    sum_mean_b_mm = 0.0

    for d in common_dates:
        with nc.Dataset(files_a[d]) as da, nc.Dataset(files_b[d]) as db:
            pa = np.asarray(da["TotalPrecip_tavg"][:], dtype=np.float64)
            pb = np.asarray(db["TotalPrecip_tavg"][:], dtype=np.float64)
        valid = np.isfinite(pa) & np.isfinite(pb) & (pa > -9000) & (pb > -9000)
        diff_kg = np.abs(pa[valid] - pb[valid])
        diff_mm = diff_kg * 86400.0
        dmax_kg = float(np.max(diff_kg)) if diff_kg.size else 0.0
        dmax_mm = float(np.max(diff_mm)) if diff_mm.size else 0.0

        sum_mean_a_mm += float(np.mean(pa[valid])) * 86400.0
        sum_mean_b_mm += float(np.mean(pb[valid])) * 86400.0

        if dmax_kg > max_abs_kgm2s:
            max_abs_kgm2s = dmax_kg
            max_abs_mmday = dmax_mm
        ym = d[:6]
        monthly_max_mm[ym] = max(monthly_max_mm.get(ym, 0.0), dmax_mm)

        c_exact = int(np.sum(diff_kg > 0.0))
        c_gt = int(np.sum(diff_mm > 1e-5))
        if c_exact > 0:
            n_days_diff_exact += 1
            total_cells_diff_exact += c_exact
            if first_diff_date is None:
                first_diff_date = d
        if c_gt > 0:
            n_days_diff_gt_1e5_mm += 1
            total_cells_diff_gt_1e5_mm += c_gt
            if first_diff_gt_1e5_date is None:
                first_diff_gt_1e5_date = d

    return {
        "pair": pair_name,
        "n_days_compared": len(common_dates),
        "first_date": common_dates[0] if common_dates else None,
        "last_date": common_dates[-1] if common_dates else None,
        "max_abs_diff_kgm2s": max_abs_kgm2s,
        "max_abs_diff_mmday": max_abs_mmday,
        "n_days_diff_exact": n_days_diff_exact,
        "n_days_diff_gt_1e5_mm": n_days_diff_gt_1e5_mm,
        "total_cell_days_diff_exact": total_cells_diff_exact,
        "total_cell_days_diff_gt_1e5_mm": total_cells_diff_gt_1e5_mm,
        "first_diff_date_exact": first_diff_date,
        "first_diff_date_gt_1e5_mm": first_diff_gt_1e5_date,
        "total_precip_mean_a_mm": sum_mean_a_mm,
        "total_precip_mean_b_mm": sum_mean_b_mm,
        "total_precip_diff_a_minus_b_mm": sum_mean_a_mm - sum_mean_b_mm,
        "monthly_max_abs_diff_mmday": monthly_max_mm,
    }


def main() -> None:
    print("[C0] Indexing DAPERT files across all runs...")
    d_da_nocdf = index_dapert_files(NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", is_monthly_prod=True)
    d_da_cdf = index_dapert_files(NM / "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020", is_monthly_prod=True)
    d_ens_2017 = index_dapert_files(NM / "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017")
    d_nw_2017 = index_dapert_files(NM / "smap_assimilation_2016_2020/sensitivity_2017/DA_nocdf_nowilt_2017")
    d_ens_2018 = index_dapert_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018")
    d_ens_corr_2018 = index_dapert_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_corr_2018")
    d_nw_2018 = index_dapert_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/DA_nocdf_nowilt_2018")
    d_da_corr_2018 = index_dapert_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/DA_corr_2018")

    # C4 check: compare 23:45 vs 00:00 in DA_nocdf for 2018-05-31 23:45 vs 2018-06-01 00:00
    print("[C4] Checking 23:45 vs 00:00 DAPERT transition inside DA_nocdf (2018-05-31 23:45 vs 2018-06-01 00:00)...")
    c4_shift_check = compare_two_dapert(
        d_da_nocdf["201805312345"], d_da_nocdf["201806010000"], check_state=True, check_obs=True
    )
    print(f"  201805312345 vs 201806010000 in DA_nocdf: forc={c4_shift_check['forc_both_pct_exact']:.2f}%, state={c4_shift_check['state_both_pct_exact']:.2f}%, obs={c4_shift_check['obs_both_pct_exact']:.2f}%")

    # Also check DA_corr_2018 obspert records vs DA_nocdf state records at 2018-01-31 23:45!
    print("[C1/C2] Comparing DAPERT pairs across all available timestamps...")
    pair_specs = [
        # (pair_id, dict_a, dict_b, check_state, check_obs, ts_filter)
        ("ENS_OPL_2017_vs_DA_nocdf", d_ens_2017, d_da_nocdf, True, False, lambda ts: ts.startswith("2017") or ts == "201801010000"),
        ("DA_nocdf_nowilt_2017_vs_DA_nocdf", d_nw_2017, d_da_nocdf, True, True, lambda ts: ts.startswith("2017") or ts == "201801010000"),
        ("ENS_OPL_2018_vs_DA_nocdf", d_ens_2018, d_da_nocdf, True, False, lambda ts: ts.startswith("2018") or ts == "201901010000"),
        ("DA_nocdf_nowilt_2018_vs_DA_nocdf", d_nw_2018, d_da_nocdf, True, True, lambda ts: ts.startswith("2018") or ts == "201901010000"),
        ("ENS_corr_2018_vs_DA_nocdf", d_ens_corr_2018, d_da_nocdf, False, False, lambda ts: ts.startswith("2018") or ts == "201901010000"),
        ("DA_corr_2018_vs_DA_nocdf", d_da_corr_2018, d_da_nocdf, False, True, lambda ts: ts.startswith("2018") or ts == "201901010000"),
        ("ENS_corr_2018_vs_DA_corr_2018", d_ens_corr_2018, d_da_corr_2018, False, False, lambda ts: ts.startswith("2018") or ts == "201901010000"),
        ("DA_cdf_vs_DA_nocdf_2016_2020", d_da_cdf, d_da_nocdf, True, True, lambda ts: ts.endswith("010000")),
    ]

    rows = []
    pair_summaries: dict[str, Any] = {}

    for pair_id, da_map, db_map, chk_st, chk_obs, ts_fn in pair_specs:
        common_ts = sorted(ts for ts in (set(da_map) & set(db_map)) if ts_fn(ts))
        print(f"  {pair_id}: {len(common_ts)} common DAPERT timestamps")
        first_div_forc = None
        first_div_state = None
        min_forc_pct = 100.0
        min_state_pct = 100.0 if chk_st else np.nan
        for ts in common_ts:
            res = compare_two_dapert(da_map[ts], db_map[ts], check_state=chk_st, check_obs=chk_obs)
            if res["forc_both_pct_exact"] < 100.0 and first_div_forc is None:
                first_div_forc = ts
            if chk_st and res["state_both_pct_exact"] < 100.0 and first_div_state is None:
                first_div_state = ts
            min_forc_pct = min(min_forc_pct, res["forc_both_pct_exact"])
            if chk_st:
                min_state_pct = min(min_state_pct, res["state_both_pct_exact"])

            status = "exact" if (res["forc_both_pct_exact"] == 100.0 and (not chk_st or res["state_both_pct_exact"] == 100.0)) else "partiel"
            rows.append({
                "pair": pair_id,
                "timestamp": ts,
                "status": status,
                "n_rec_a": res["n_rec_a"],
                "n_rec_b": res["n_rec_b"],
                "forc_ntrmdt_pct_exact": res["forc_ntrmdt_pct_exact"],
                "forc_rseed_pct_exact": res["forc_rseed_pct_exact"],
                "forc_both_pct_exact": res["forc_both_pct_exact"],
                "forc_ntrmdt_max_abs_diff": res["forc_ntrmdt_max_abs_diff"],
                "state_ntrmdt_pct_exact": res["state_ntrmdt_pct_exact"],
                "state_rseed_pct_exact": res["state_rseed_pct_exact"],
                "state_both_pct_exact": res["state_both_pct_exact"],
                "state_ntrmdt_max_abs_diff": res["state_ntrmdt_max_abs_diff"],
                "obs_both_pct_exact": res["obs_both_pct_exact"],
                "file_a": str(da_map[ts].relative_to(NOAHMP)),
                "file_b": str(db_map[ts].relative_to(NOAHMP)),
            })

        overall = "exact" if (min_forc_pct == 100.0 and (not chk_st or min_state_pct == 100.0)) else "partiel"
        pair_summaries[pair_id] = {
            "n_dates": len(common_ts),
            "overall_status": overall,
            "min_forc_both_pct_exact": min_forc_pct,
            "min_state_both_pct_exact": None if not chk_st else min_state_pct,
            "first_div_forc_ts": first_div_forc,
            "first_div_state_ts": first_div_state,
        }
        print(f"    -> {overall} | min_forc={min_forc_pct:.4f}% (first_div={first_div_forc}) | min_state={min_state_pct} (first_div={first_div_state})")

    # Check if ENS_OPL_2018 (post-June) matches DA_nocdf_nowilt_2018 (post-June)!
    print("[C2-extra] Checking ENS_OPL_2018 vs DA_nocdf_nowilt_2018 (both restarted at June)...")
    extra_ens_nw_2018 = {}
    for ts in sorted(set(d_ens_2018) & set(d_nw_2018)):
        r = compare_two_dapert(d_ens_2018[ts], d_nw_2018[ts], check_state=True, check_obs=False)
        extra_ens_nw_2018[ts] = {"forc_pct": r["forc_both_pct_exact"], "state_pct": r["state_both_pct_exact"]}

    df_pair = pd.DataFrame(rows)
    out_csv = STEP1_DIR / "perturbation_pairing.csv"
    df_pair.to_csv(out_csv, index=False)
    print(f"  -> Wrote {out_csv} ({len(df_pair)} rows)")

    # C3: Independent daily TotalPrecip_tavg verification
    print("[C3] Computing cell-by-cell daily TotalPrecip_tavg comparisons...")
    h_da_nocdf = index_hist_files(NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", is_monthly_prod=True)
    h_da_cdf = index_hist_files(NM / "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020", is_monthly_prod=True)
    h_opl = index_hist_files(NM / "smap_assimilation_2016_2020/OPL_noirr_2016_2020", is_monthly_prod=True)
    h_ens_2017 = index_hist_files(NM / "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017")
    h_nw_2017 = index_hist_files(NM / "smap_assimilation_2016_2020/sensitivity_2017/DA_nocdf_nowilt_2017")
    h_ens_2018 = index_hist_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018")
    h_ens_corr_2018 = index_hist_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_corr_2018")
    h_nw_2018 = index_hist_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/DA_nocdf_nowilt_2018")
    h_da_corr_2018 = index_hist_files(NM / "smap_assimilation_2016_2020/sensitivity_2018/DA_corr_2018")

    c3_pairs = [
        ("ENS_OPL_2017_vs_DA_nocdf", h_ens_2017, h_da_nocdf, "20170102", "20180101"),
        ("DA_nocdf_nowilt_2017_vs_DA_nocdf", h_nw_2017, h_da_nocdf, "20170102", "20180101"),
        ("ENS_OPL_2018_vs_DA_nocdf", h_ens_2018, h_da_nocdf, "20180102", "20190101"),
        ("DA_nocdf_nowilt_2018_vs_DA_nocdf", h_nw_2018, h_da_nocdf, "20180102", "20190101"),
        ("ENS_OPL_2018_vs_DA_nocdf_nowilt_2018", h_ens_2018, h_nw_2018, "20180102", "20190101"),
        ("ENS_corr_2018_vs_DA_nocdf", h_ens_corr_2018, h_da_nocdf, "20180102", "20190101"),
        ("DA_corr_2018_vs_DA_nocdf", h_da_corr_2018, h_da_nocdf, "20180102", "20190101"),
        ("ENS_corr_2018_vs_DA_corr_2018", h_ens_corr_2018, h_da_corr_2018, "20180102", "20190101"),
        ("DA_cdf_vs_DA_nocdf_2016_2020", h_da_cdf, h_da_nocdf, "20160102", "20210101"),
        ("DA_nocdf_2018_vs_OPL_2018", h_da_nocdf, h_opl, "20180102", "20190101"),
        ("ENS_corr_2018_vs_OPL_2018", h_ens_corr_2018, h_opl, "20180102", "20190101"),
    ]

    c3_results = []
    for pname, ha, hb, dmin, dmax in c3_pairs:
        res = compare_daily_precip(pname, ha, hb, dmin, dmax)
        c3_results.append(res)
        print(
            f"  [C3] {pname}: days={res['n_days_compared']} | max_diff={res['max_abs_diff_mmday']:.6f} mm/d "
            f"| days_diff_exact={res['n_days_diff_exact']} (>1e-5mm: {res['n_days_diff_gt_1e5_mm']}, first={res['first_diff_date_gt_1e5_mm']}) "
            f"| sum_diff={res['total_precip_diff_a_minus_b_mm']:+.4f} mm"
        )

    cache_path = CACHE_DIR / "step1_partC_audit.json"
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "C1_C2_pair_summaries": pair_summaries,
                "C2_extra_ENS_OPL_2018_vs_nowilt_2018": extra_ens_nw_2018,
                "C3_daily_precip_verification": c3_results,
                "C4_2345_vs_0000_shift_in_DA_nocdf": c4_shift_check,
            },
            fh,
            indent=2,
        )
    print(f"  -> Wrote {cache_path}")


if __name__ == "__main__":
    main()
