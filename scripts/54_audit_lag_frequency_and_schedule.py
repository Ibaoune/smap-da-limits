#!/usr/bin/env python3
"""
Step 1 Complement Audit: Jun-Dec 2018 perturbation lag, effective forcing perturbation
frequency (1/4 vs 4/4 steps), k=1 bug uncertainty, effective daily ensemble spread,
and 60-month ENS 2016-2020 restart schedule.

Description:
    1. Jun-Dec 2018 lag forensics (ENS_OPL_2018 & DA_nocdf_nowilt_2018 vs DA_nocdf):
       - 1a: Split C3 daily TotalPrecip_tavg comparison into Jan-May vs Jun-Dec 2018.
       - 1b: Advance lagged LIS_DAPERT by 1 forcing draw (1h) and 1 state draw (3h)
             across all 16,030 x 20 tiles using the D3-validated standalone GMAO
             Fortran driver (results/caches/gmao_replay/replay_gmao_driver) and
             re-compare rseed and ntrmdt against DA_nocdf on all Jun-Dec 2018 dates.
       - 1c: Compute ntrmdt Pearson correlations before and after 1-draw realignment.
       - 1d: Establish whether Jun-Dec 2018 is the same lagged sequence or independent.
    2. Effective forcing perturbation frequency & D4 re-validation:
       - 2b: Re-run D4 on the 35 validated cells (March & July 2018) with exact LISF
             5x5 IDW conserv_interp IMERG (matching OPL to ~0.0004 mm/d) and MERRA2
             hourly SWGDN, testing two variants: perturbation at 1-of-4 15-min steps
             (:00 only, actual LISF behavior) vs all 4/4 steps. Compare both variants
             to archived LIS daily TotalPrecip_tavg and SWdown_f_tavg (bias, RMSE, r,
             and OPL-referenced ratios ENS/OPL and DA/OPL).
       - 2c: Recompute k=1 bug effect (mm and %) and 35-cell uncertainty (SE, 95% CI, IQR).
       - 2d: Compute full-domain 2018 annual precipitation & SWdown across all 6 runs
             (OPL, OL_DAIC, ENS_OPL, DA_nocdf, ENS_corr, DA_corr) and compare to D4.
       - 2e: Compute effective daily inter-member std (CV) for precipitation (vs 0.50)
             and shortwave radiation (vs 0.30).
    3. Exact 60-month schedule of start times and restarts for DA_nocdf and DA_cdf
       (2016-01 to 2020-12) to specify ENS 2016-2020 and monthly DAPERT verification.

Outputs:
    manuscript/data/step1/perturbation_lag_2018_audit.csv
    manuscript/data/step1/forcing_frequency_validation.csv
    manuscript/data/step1/ens_2016_2020_monthly_schedule.csv
    results/caches/step1_complement_audit.json

Usage:
    python scripts/54_audit_lag_frequency_and_schedule.py
Dependencies:
    numpy, pandas, netCDF4, h5py; Python standard library; internal module smap_da_limits.paths.
Author: M. El Aabaribaoune (@um6p)
Created: 2026-12-19    Last modified: 2026-12-19
"""

from __future__ import annotations

import calendar
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import netCDF4 as nc
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from smap_da_limits.paths import load_paths  # noqa: E402

PATHS = load_paths()
NOAHMP = Path(os.path.realpath(PATHS.noahmp_root))
NM = NOAHMP / "experiments/NorthMor"
SMAP_DIR = NM / "smap_assimilation_2016_2020"
IMERG_DIR = NOAHMP / "data/forcing/IMERG/raw"
MERRA2_RAD_DIR = NOAHMP / "data/forcing/MERRA2/M2T1NXRAD"

STEP1_DATA = REPO_ROOT / "manuscript/data/step1"
CACHE_DIR = REPO_ROOT / "results/caches"
REPLAY_BIN = CACHE_DIR / "gmao_replay/replay_gmao_driver"

N_CELLS = 16030
N_ENS = 20
N_TILES = N_CELLS * N_ENS
NRANDSEED = 35
REC_BYTES = N_TILES * 4


# ---------------------------------------------------------------------------
# Fortran DAPERT binary reader (exact layout verified in script 51)
# ---------------------------------------------------------------------------
def read_dapert(path: Path) -> dict[str, np.ndarray]:
    """Read big-endian Fortran unformatted LIS_DAPERT_*.bin."""
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as fh:
        def read_rec(dtype: str) -> np.ndarray:
            hdr = np.frombuffer(fh.read(4), dtype=">i4")[0]
            assert hdr == REC_BYTES, f"Unexpected record size {hdr} in {path}"
            arr = np.frombuffer(fh.read(REC_BYTES), dtype=dtype).reshape(N_CELLS, N_ENS)
            trl = np.frombuffer(fh.read(4), dtype=">i4")[0]
            assert trl == REC_BYTES
            return arr.copy()

        f_nt = np.stack([read_rec(">f4") for _ in range(2)], axis=0)
        f_rs = np.stack([read_rec(">i4") for _ in range(NRANDSEED)], axis=0)
        out["forc_ntrmdt"] = f_nt  # (2, 16030, 20)
        out["forc_rseed"] = f_rs   # (35, 16030, 20)

        rem = os.path.getsize(path) - fh.tell()
        n_rem = rem // (REC_BYTES + 8)
        if n_rem >= 39:
            s_nt = np.stack([read_rec(">f4") for _ in range(4)], axis=0)
            s_rs = np.stack([read_rec(">i4") for _ in range(NRANDSEED)], axis=0)
            out["state_ntrmdt"] = s_nt  # (4, 16030, 20)
            out["state_rseed"] = s_rs   # (35, 16030, 20)
    return out


# ---------------------------------------------------------------------------
# Reconstruct exact 4x8 MPI subdomain stencil map for ALL 16,030 land cells
# ---------------------------------------------------------------------------
def build_full_domain_stencils() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact generate_white_field (random_fields.F90:488-510) predecessor map
    across all 32 MPI subdomains (4 x 8) for all 16,030 land cells.
    """
    rst_p = SMAP_DIR / "OPL_noirr_2016_2020/restarts/LIS_RST_NOAHMP401_201801010000.d01.nc"
    with nc.Dataset(rst_p) as ds:
        lat_t = np.asarray(ds["lat"][:], dtype=np.float64)
        lon_t = np.asarray(ds["lon"][:], dtype=np.float64)
    r_t = np.rint((lat_t - 30.0) / 0.05).astype(int)
    c_t = np.rint((lon_t - (-10.0)) / 0.05).astype(int)
    assert len(r_t) == N_CELLS

    rc_to_cid = np.full((121, 181), -1, dtype=np.int32)
    rc_to_cid[r_t, c_t] = np.arange(N_CELLS, dtype=np.int32)
    rows_cols = np.column_stack([r_t, c_t]).astype(np.int32)

    ny_stencil = np.ones(N_CELLS, dtype=np.int32)
    target_pos = np.ones(N_CELLS, dtype=np.int32)
    pred_cid = np.full(N_CELLS, -1, dtype=np.int32)
    is_coastal_water_pred = np.zeros(N_CELLS, dtype=bool)

    # Exact 4x8 MPI decomposition (46,45,45,45) x (16,15,...,15) verified in scripts/51 & 52
    x_splits = [0, 46, 91, 136, 181]
    y_splits = [0, 16, 31, 46, 61, 76, 91, 106, 121]
    for px in range(4):
        for py in range(8):
            c0_s, c1_s = x_splits[px], x_splits[px + 1]
            r0_s, r1_s = y_splits[py], y_splits[py + 1]
            parity = 0
            prev_is_land = False
            prev_land_cid = -1
            for c in range(c0_s, c1_s):
                for r in range(r0_s, r1_s):
                    cur_cid = int(rc_to_cid[r, c])
                    if cur_cid >= 0:
                        if parity == 0:
                            ny_stencil[cur_cid] = 1
                            target_pos[cur_cid] = 1
                            pred_cid[cur_cid] = -1
                            is_coastal_water_pred[cur_cid] = False
                        else:
                            ny_stencil[cur_cid] = 2
                            target_pos[cur_cid] = 2
                            if prev_is_land:
                                pred_cid[cur_cid] = prev_land_cid
                                is_coastal_water_pred[cur_cid] = False
                            else:
                                pred_cid[cur_cid] = -1
                                is_coastal_water_pred[cur_cid] = True
                    prev_is_land = (cur_cid >= 0)
                    prev_land_cid = cur_cid
                    parity = 1 - parity

    n_coastal = int(is_coastal_water_pred.sum())
    print(f"  [Stencil] Full-domain 4x8 stencil built: total={N_CELLS}, coastal_water_pred={n_coastal} (expected 90)")
    assert n_coastal == 90, f"Expected 90 coastal water-pred cells, got {n_coastal}"
    return ny_stencil, target_pos, pred_cid, is_coastal_water_pred, rows_cols


def advance_dapert_one_step(
    ntrmdt_in: np.ndarray,
    rseed_in: np.ndarray,
    ny_stencil: np.ndarray,
    target_pos: np.ndarray,
    pred_cid: np.ndarray,
    n_pert: int,
    ptype_int: int,
    dtstep: float,
    tcorr: float,
    std_vec: list[float],
    ccorr_mat: np.ndarray,
    tag: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advance all 16,030 x 20 tiles by exactly 1 GMAO draw using the D3-validated
    standalone Fortran binary replay_gmao_driver.
    Returns: (final_ntrmdt [n_pert, 16030, 20], final_rseed [35, 16030, 20]).
    """
    tmp_dir = CACHE_DIR / "gmao_replay"
    in_bin = tmp_dir / f"adv_in_{tag}.bin"
    out_bin = tmp_dir / f"adv_out_{tag}.bin"

    # Coldstart dummy seed for the 90 water-predecessor cells (their ntrmdt already diverged in Feb)
    dummy_rseed = np.zeros((NRANDSEED, 1, N_ENS), dtype=">i4")
    dummy_rseed[0, 0, :] = -12345
    dummy_nt = np.zeros((n_pert, 1, N_ENS), dtype=">f4")

    # Note Fortran binary is compiled with -fconvert=big-endian!
    with open(in_bin, "wb") as fh:
        np.array([N_CELLS, N_ENS, n_pert, 1, ptype_int], dtype=">i4").tofile(fh)
        np.array([dtstep, tcorr, 2.5, 0.05, 0.05], dtype=">f4").tofile(fh)
        np.array(std_vec, dtype=">f4").tofile(fh)
        np.asarray(ccorr_mat, dtype=">f4").T.tofile(fh)  # Fortran column-major
        ny_stencil.astype(">i4").tofile(fh)
        target_pos.astype(">i4").tofile(fh)

        # Write per-cell (ntrmdt_s, rseed_s) in Fortran column-major order:
        #   ntrmdt_s(n_pert, 1, ny_s, n_ens) -> C shape (n_ens, ny_s, 1, n_pert)
        #   rseed_s(35, 1, ny_s, n_ens)      -> C shape (n_ens, ny_s, 1, 35)
        # Pre-transpose for fast slicing: (16030, 20, n_pert) and (16030, 20, 35)
        nt_t = np.ascontiguousarray(np.transpose(ntrmdt_in, (1, 2, 0)), dtype=">f4")
        rs_t = np.ascontiguousarray(np.transpose(rseed_in, (1, 2, 0)), dtype=">i4")
        # Valid initialized seed/ntrmdt from tile 0 for the 90 water-predecessor cells (avoids NaN in nr_gasdev)
        dum_nt_1 = nt_t[0]
        dum_rs_1 = rs_t[0]

        for ic in range(N_CELLS):
            if ny_stencil[ic] == 1:
                nt_t[ic].astype(">f4").tofile(fh)  # (20, n_pert)
                rs_t[ic].astype(">i4").tofile(fh)  # (20, 35)
            else:
                pc = int(pred_cid[ic])
                if pc >= 0:
                    # (20, 2, n_pert): index 0 = pred, index 1 = target (explicit >f4/>i4 because np.stack resets endianness!)
                    nt_pair = np.stack([nt_t[pc], nt_t[ic]], axis=1).astype(">f4")
                    rs_pair = np.stack([rs_t[pc], rs_t[ic]], axis=1).astype(">i4")
                else:
                    nt_pair = np.stack([dum_nt_1, nt_t[ic]], axis=1).astype(">f4")
                    rs_pair = np.stack([dum_rs_1, rs_t[ic]], axis=1).astype(">i4")
                nt_pair.tofile(fh)
                rs_pair.tofile(fh)

    res = subprocess.run([str(REPLAY_BIN), str(in_bin), str(out_bin)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"replay_gmao_driver failed ({tag}): {res.stderr}\n{res.stdout}")

    with open(out_bin, "rb") as fh:
        # Fortran order: final_ntrmdt(n_pert, n_ens, n_cells) -> C (n_cells, n_ens, n_pert)
        f_nt_raw = np.frombuffer(fh.read(n_pert * N_ENS * N_CELLS * 4), dtype=">f4").reshape(N_CELLS, N_ENS, n_pert)
        f_rs_raw = np.frombuffer(fh.read(NRANDSEED * N_ENS * N_CELLS * 4), dtype=">i4").reshape(N_CELLS, N_ENS, NRANDSEED)

    # Clean temp binaries to save space
    in_bin.unlink(missing_ok=True)
    out_bin.unlink(missing_ok=True)

    f_nt = np.transpose(f_nt_raw, (2, 0, 1)).astype(np.float32)  # (n_pert, 16030, 20)
    f_rs = np.transpose(f_rs_raw, (2, 0, 1)).astype(np.int32)    # (35, 16030, 20)
    return f_nt, f_rs


# ---------------------------------------------------------------------------
# PART 1: Jun-Dec 2018 lag forensics (1a, 1b, 1c, 1d)
# ---------------------------------------------------------------------------
def run_part1_lag_audit(
    ny_stencil: np.ndarray,
    target_pos: np.ndarray,
    pred_cid: np.ndarray,
    is_coastal: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n=== PART 1: Jun-Dec 2018 Perturbation Lag Forensics ===")
    non_coastal = ~is_coastal

    # --- 1a: Split C3 daily TotalPrecip_tavg into Jan-May vs Jun-Dec 2018 ---
    print("[1a] Computing Jan-May vs Jun-Dec 2018 daily TotalPrecip_tavg cell-by-cell...")
    pairs_1a = [
        ("ENS_OPL_2018_vs_DA_nocdf", SMAP_DIR / "sensitivity_2018/ENS_OPL_2018"),
        ("DA_nocdf_nowilt_2018_vs_DA_nocdf", SMAP_DIR / "sensitivity_2018/DA_nocdf_nowilt_2018"),
    ]
    da_root = SMAP_DIR / "DA_nocdf_noirr_2016_2020"

    # Build list of all 365 daily timestamps in 2018: 20180102 .. 20190101
    dates_2018 = [dt.date(2018, 1, 2) + dt.timedelta(days=k) for k in range(365)]

    # Preload DA_nocdf daily 2018 mask
    fp0 = da_root / "output/2018-01/SURFACEMODEL/201801/LIS_HIST_201801020000.d01.nc"
    with nc.Dataset(fp0) as ds:
        valid_mask = ~np.ma.getmaskarray(ds["TotalPrecip_tavg"][:])

    c3_split_results: dict[str, Any] = {}
    for pname, run_dir in pairs_1a:
        # Also track exact transition dates 20180531, 20180601, 20180602
        buckets = {
            "Jan-May (20180102-20180531)": {"dates": [], "max_abs": 0.0, "n_days_ex": 0, "n_days_1e5": 0, "cell_days_ex": 0, "cell_days_1e5": 0, "cells_ex": np.zeros(N_CELLS, dtype=bool), "cells_1e5": np.zeros(N_CELLS, dtype=bool), "sum_a": 0.0, "sum_b": 0.0},
            "Jan-May_incl_Jun01 (20180102-20180601)": {"dates": [], "max_abs": 0.0, "n_days_ex": 0, "n_days_1e5": 0, "cell_days_ex": 0, "cell_days_1e5": 0, "cells_ex": np.zeros(N_CELLS, dtype=bool), "cells_1e5": np.zeros(N_CELLS, dtype=bool), "sum_a": 0.0, "sum_b": 0.0},
            "Jun-Dec (20180601-20190101)": {"dates": [], "max_abs": 0.0, "n_days_ex": 0, "n_days_1e5": 0, "cell_days_ex": 0, "cell_days_1e5": 0, "cells_ex": np.zeros(N_CELLS, dtype=bool), "cells_1e5": np.zeros(N_CELLS, dtype=bool), "sum_a": 0.0, "sum_b": 0.0},
            "Jun-Dec_from_Jun02 (20180602-20190101)": {"dates": [], "max_abs": 0.0, "n_days_ex": 0, "n_days_1e5": 0, "cell_days_ex": 0, "cell_days_1e5": 0, "cells_ex": np.zeros(N_CELLS, dtype=bool), "cells_1e5": np.zeros(N_CELLS, dtype=bool), "sum_a": 0.0, "sum_b": 0.0},
        }
        boundary_info = {}

        for d in dates_2018:
            ymd = d.strftime("%Y%m%d")
            # LIS_HIST_YYYYMMDD0000 belongs to the month of (d - 1 day) in DA_nocdf monthly folders!
            prev = d - dt.timedelta(days=1)
            ym_folder = prev.strftime("%Y-%m")
            sub_ym = d.strftime("%Y%m")
            fp_b = da_root / f"output/{ym_folder}/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd}0000.d01.nc"
            fp_a = run_dir / f"output/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd}0000.d01.nc"
            with nc.Dataset(fp_a) as dsa, nc.Dataset(fp_b) as dsb:
                pa = np.asarray(dsa["TotalPrecip_tavg"][:], dtype=np.float64)[valid_mask] * 86400.0
                pb = np.asarray(dsb["TotalPrecip_tavg"][:], dtype=np.float64)[valid_mask] * 86400.0

            diff = np.abs(pa - pb)
            dmax = float(diff.max())
            m_ex = diff > 0.0
            m_1e5 = diff > 1e-5
            n_ex = int(m_ex.sum())
            n_1e5 = int(m_1e5.sum())

            if ymd in ("20180531", "20180601", "20180602", "20180603"):
                boundary_info[ymd] = {
                    "max_abs_mmday": dmax,
                    "n_cells_diff_exact": n_ex,
                    "n_cells_diff_gt_1e5": n_1e5,
                    "n_non_coastal_diff_exact": int((m_ex & non_coastal).sum()),
                }

            target_bkts = []
            if d <= dt.date(2018, 5, 31):
                target_bkts.append("Jan-May (20180102-20180531)")
            if d <= dt.date(2018, 6, 1):
                target_bkts.append("Jan-May_incl_Jun01 (20180102-20180601)")
            if d >= dt.date(2018, 6, 1):
                target_bkts.append("Jun-Dec (20180601-20190101)")
            if d >= dt.date(2018, 6, 2):
                target_bkts.append("Jun-Dec_from_Jun02 (20180602-20190101)")

            for bk in target_bkts:
                b = buckets[bk]
                b["dates"].append(ymd)
                if dmax > b["max_abs"]:
                    b["max_abs"] = dmax
                if n_ex > 0:
                    b["n_days_ex"] += 1
                    b["cell_days_ex"] += n_ex
                    b["cells_ex"] |= m_ex
                if n_1e5 > 0:
                    b["n_days_1e5"] += 1
                    b["cell_days_1e5"] += n_1e5
                    b["cells_1e5"] |= m_1e5
                b["sum_a"] += float(pa.mean())
                b["sum_b"] += float(pb.mean())

        summary_p = {"boundary_days": boundary_info, "periods": {}}
        for bk, b in buckets.items():
            summary_p["periods"][bk] = {
                "n_days": len(b["dates"]),
                "max_abs_diff_mmday": b["max_abs"],
                "n_days_diff_exact": b["n_days_ex"],
                "n_days_diff_gt_1e5_mm": b["n_days_1e5"],
                "n_unique_cells_diff_exact": int(b["cells_ex"].sum()),
                "n_unique_cells_diff_gt_1e5_mm": int(b["cells_1e5"].sum()),
                "total_cell_days_diff_exact": b["cell_days_ex"],
                "total_cell_days_diff_gt_1e5_mm": b["cell_days_1e5"],
                "total_precip_a_mm": b["sum_a"],
                "total_precip_b_mm": b["sum_b"],
                "total_precip_diff_mm": b["sum_a"] - b["sum_b"],
            }
        c3_split_results[pname] = summary_p
        p1 = summary_p["periods"]["Jan-May_incl_Jun01 (20180102-20180601)"]
        p2 = summary_p["periods"]["Jun-Dec_from_Jun02 (20180602-20190101)"]
        print(
            f"  [1a] {pname}:\n"
            f"       Boundary: {boundary_info}\n"
            f"       Jan-May (151d): max={p1['max_abs_diff_mmday']:.4f} mm/d, days_diff={p1['n_days_diff_exact']}/{p1['n_days']}, unique_cells={p1['n_unique_cells_diff_exact']}, diff={p1['total_precip_diff_mm']:+.4f} mm\n"
            f"       Jun-Dec (214d): max={p2['max_abs_diff_mmday']:.4f} mm/d, days_diff={p2['n_days_diff_exact']}/{p2['n_days']}, unique_cells={p2['n_unique_cells_diff_exact']}, diff={p2['total_precip_diff_mm']:+.4f} mm"
        )

    # --- 1b & 1c: Advance Jun-Dec 2018 DAPERT by 1 forcing draw & 1 state draw, re-compare + correlate ---
    print("\n[1b/1c] Advancing Jun-Dec 2018 DAPERT by 1 draw (forcing 1h, state 3h) on all 16,030x20 tiles...")
    cc_forc = np.array([[1.0, -0.8], [-0.8, 1.0]], dtype=np.float32)
    cc_state = np.eye(4, dtype=np.float32)

    jundec_dates = [
        ("201806302345", "2018-06", "201806"),
        ("201807312345", "2018-07", "201807"),
        ("201808312345", "2018-08", "201808"),
        ("201809302345", "2018-09", "201809"),
        ("201810312345", "2018-10", "201810"),
        ("201811302345", "2018-11", "201811"),
        ("201812312345", "2018-12", "201812"),
        ("201901010000", "2018-12", "201901"),
    ]

    lag_rows: list[dict[str, Any]] = []
    lag_summary: dict[str, Any] = {}

    def corr_pair(a: np.ndarray, b: np.ndarray) -> float:
        x = a.ravel().astype(np.float64)
        y = b.ravel().astype(np.float64)
        return float(np.corrcoef(x, y)[0, 1])

    for pname, run_dir in pairs_1a:
        run_short = pname.split("_vs_")[0]
        # First verify exact transition point: 201805312345 (+1 draw) vs DA_nocdf 201806010000!
        f_may31_a = run_dir / "output/DAPERT/201805/LIS_DAPERT_201805312345.d01.bin"
        f_jun01_b = da_root / "output/2018-05/DAPERT/201806/LIS_DAPERT_201806010000.d01.bin"
        da_may31 = read_dapert(f_may31_a)
        db_jun01 = read_dapert(f_jun01_b)
        adv_f_nt_t0, adv_f_rs_t0 = advance_dapert_one_step(
            da_may31["forc_ntrmdt"], da_may31["forc_rseed"],
            ny_stencil, target_pos, pred_cid,
            n_pert=2, ptype_int=1, dtstep=900.0, tcorr=86400.0, std_vec=[0.30, 0.50], ccorr_mat=cc_forc,
            tag=f"{run_short}_f_may31",
        )
        adv_s_nt_t0, adv_s_rs_t0 = advance_dapert_one_step(
            da_may31["state_ntrmdt"], da_may31["state_rseed"],
            ny_stencil, target_pos, pred_cid,
            n_pert=4, ptype_int=0, dtstep=900.0, tcorr=43200.0, std_vec=[0.004, 0.0, 0.0, 0.0], ccorr_mat=cc_state,
            tag=f"{run_short}_s_may31",
        )
        t0_check = {
            "transition": f"{run_short} 201805312345 (+1 draw) vs DA_nocdf 201806010000",
            "forc_rseed_pct_all": float(np.all(adv_f_rs_t0 == db_jun01["forc_rseed"], axis=0).mean() * 100.0),
            "forc_ntrmdt_pct_all": float(np.all(adv_f_nt_t0 == db_jun01["forc_ntrmdt"], axis=0).mean() * 100.0),
            "forc_ntrmdt_pct_noncoastal": float(np.all(adv_f_nt_t0[:, non_coastal, :] == db_jun01["forc_ntrmdt"][:, non_coastal, :], axis=0).mean() * 100.0),
            "state_rseed_pct_all": float(np.all(adv_s_rs_t0 == db_jun01["state_rseed"], axis=0).mean() * 100.0),
            "state_ntrmdt_pct_all": float(np.all(adv_s_nt_t0 == db_jun01["state_ntrmdt"], axis=0).mean() * 100.0),
            "state_ntrmdt_pct_noncoastal": float(np.all(adv_s_nt_t0[:, non_coastal, :] == db_jun01["state_ntrmdt"][:, non_coastal, :], axis=0).mean() * 100.0),
        }
        print(f"  [1b-transition] {t0_check}")

        # Now iterate all 8 Jun-Dec 2018 timestamps
        f_r_before_all, f_r_after_all = [], []
        s_r_before_all, s_r_after_all = [], []
        f_rs_after_list, f_nt_after_list = [], []
        s_rs_after_list, s_nt_after_list = [], []

        for ts, da_ym, sub_ym in jundec_dates:
            fp_a = run_dir / f"output/DAPERT/{sub_ym}/LIS_DAPERT_{ts}.d01.bin"
            fp_b = da_root / f"output/{da_ym}/DAPERT/{sub_ym}/LIS_DAPERT_{ts}.d01.bin"
            da_d = read_dapert(fp_a)
            db_d = read_dapert(fp_b)

            # Advance run A by 1 forcing draw and 1 state draw
            f_nt_adv, f_rs_adv = advance_dapert_one_step(
                da_d["forc_ntrmdt"], da_d["forc_rseed"],
                ny_stencil, target_pos, pred_cid,
                n_pert=2, ptype_int=1, dtstep=900.0, tcorr=86400.0, std_vec=[0.30, 0.50], ccorr_mat=cc_forc,
                tag=f"{run_short}_f_{ts}",
            )
            s_nt_adv, s_rs_adv = advance_dapert_one_step(
                da_d["state_ntrmdt"], da_d["state_rseed"],
                ny_stencil, target_pos, pred_cid,
                n_pert=4, ptype_int=0, dtstep=900.0, tcorr=43200.0, std_vec=[0.004, 0.0, 0.0, 0.0], ccorr_mat=cc_state,
                tag=f"{run_short}_s_{ts}",
            )

            # Metrics BEFORE realignment
            f_rs_bef = float(np.all(da_d["forc_rseed"] == db_d["forc_rseed"], axis=0).mean() * 100.0)
            f_nt_bef = float(np.all(da_d["forc_ntrmdt"] == db_d["forc_ntrmdt"], axis=0).mean() * 100.0)
            f_both_bef = float((np.all(da_d["forc_rseed"] == db_d["forc_rseed"], axis=0) & np.all(da_d["forc_ntrmdt"] == db_d["forc_ntrmdt"], axis=0)).mean() * 100.0)
            s_rs_bef = float(np.all(da_d["state_rseed"] == db_d["state_rseed"], axis=0).mean() * 100.0)
            s_nt_bef = float(np.all(da_d["state_ntrmdt"] == db_d["state_ntrmdt"], axis=0).mean() * 100.0)
            s_both_bef = float((np.all(da_d["state_rseed"] == db_d["state_rseed"], axis=0) & np.all(da_d["state_ntrmdt"] == db_d["state_ntrmdt"], axis=0)).mean() * 100.0)

            # Metrics AFTER +1 draw realignment
            f_rs_aft = float(np.all(f_rs_adv == db_d["forc_rseed"], axis=0).mean() * 100.0)
            f_nt_aft = float(np.all(f_nt_adv == db_d["forc_ntrmdt"], axis=0).mean() * 100.0)
            f_nt_aft_nc = float(np.all(f_nt_adv[:, non_coastal, :] == db_d["forc_ntrmdt"][:, non_coastal, :], axis=0).mean() * 100.0)
            f_both_aft = float((np.all(f_rs_adv == db_d["forc_rseed"], axis=0) & np.all(f_nt_adv == db_d["forc_ntrmdt"], axis=0)).mean() * 100.0)
            f_maxdiff_nc = float(np.max(np.abs(f_nt_adv[:, non_coastal, :].astype(np.float64) - db_d["forc_ntrmdt"][:, non_coastal, :].astype(np.float64))))

            s_rs_aft = float(np.all(s_rs_adv == db_d["state_rseed"], axis=0).mean() * 100.0)
            s_nt_aft = float(np.all(s_nt_adv == db_d["state_ntrmdt"], axis=0).mean() * 100.0)
            s_nt_aft_nc = float(np.all(s_nt_adv[:, non_coastal, :] == db_d["state_ntrmdt"][:, non_coastal, :], axis=0).mean() * 100.0)
            s_both_aft = float((np.all(s_rs_adv == db_d["state_rseed"], axis=0) & np.all(s_nt_adv == db_d["state_ntrmdt"], axis=0)).mean() * 100.0)
            s_maxdiff_nc = float(np.max(np.abs(s_nt_adv[:, non_coastal, :].astype(np.float64) - db_d["state_ntrmdt"][:, non_coastal, :].astype(np.float64))))

            # Correlations BEFORE and AFTER (all 16,030 cells AND 15,940 non-coastal)
            r_f_sw_bef = corr_pair(da_d["forc_ntrmdt"][0], db_d["forc_ntrmdt"][0])
            r_f_rn_bef = corr_pair(da_d["forc_ntrmdt"][1], db_d["forc_ntrmdt"][1])
            r_f_all_bef = corr_pair(da_d["forc_ntrmdt"], db_d["forc_ntrmdt"])
            r_f_sw_aft = corr_pair(f_nt_adv[0], db_d["forc_ntrmdt"][0])
            r_f_rn_aft = corr_pair(f_nt_adv[1], db_d["forc_ntrmdt"][1])
            r_f_all_aft = corr_pair(f_nt_adv, db_d["forc_ntrmdt"])
            r_f_nc_aft = corr_pair(f_nt_adv[:, non_coastal, :], db_d["forc_ntrmdt"][:, non_coastal, :])

            r_s_l1_bef = corr_pair(da_d["state_ntrmdt"][0], db_d["state_ntrmdt"][0])
            r_s_all_bef = corr_pair(da_d["state_ntrmdt"], db_d["state_ntrmdt"])
            r_s_l1_aft = corr_pair(s_nt_adv[0], db_d["state_ntrmdt"][0])
            r_s_all_aft = corr_pair(s_nt_adv, db_d["state_ntrmdt"])
            r_s_nc_aft = corr_pair(s_nt_adv[:, non_coastal, :], db_d["state_ntrmdt"][:, non_coastal, :])

            f_r_before_all.append(r_f_all_bef)
            f_r_after_all.append(r_f_all_aft)
            s_r_before_all.append(r_s_all_bef)
            s_r_after_all.append(r_s_all_aft)
            f_rs_after_list.append(f_rs_aft)
            f_nt_after_list.append(f_nt_aft)
            s_rs_after_list.append(s_rs_aft)
            s_nt_after_list.append(s_nt_aft)

            lag_rows.append({
                "pair": pname,
                "timestamp": ts,
                "forc_rseed_pct_before": round(f_rs_bef, 4),
                "forc_ntrmdt_pct_before": round(f_nt_bef, 4),
                "forc_both_pct_before": round(f_both_bef, 4),
                "forc_rseed_pct_after_1draw": round(f_rs_aft, 4),
                "forc_ntrmdt_pct_after_1draw": round(f_nt_aft, 4),
                "forc_ntrmdt_pct_noncoastal_after_1draw": round(f_nt_aft_nc, 4),
                "forc_both_pct_after_1draw": round(f_both_aft, 4),
                "forc_max_abs_diff_noncoastal_after": f_maxdiff_nc,
                "forc_r_sw_before": round(r_f_sw_bef, 6),
                "forc_r_rain_before": round(r_f_rn_bef, 6),
                "forc_r_all_before": round(r_f_all_bef, 6),
                "forc_r_sw_after": round(r_f_sw_aft, 6),
                "forc_r_rain_after": round(r_f_rn_aft, 6),
                "forc_r_all_after": round(r_f_all_aft, 6),
                "forc_r_noncoastal_after": round(r_f_nc_aft, 6),
                "state_rseed_pct_before": round(s_rs_bef, 4),
                "state_ntrmdt_pct_before": round(s_nt_bef, 4),
                "state_both_pct_before": round(s_both_bef, 4),
                "state_rseed_pct_after_1draw": round(s_rs_aft, 4),
                "state_ntrmdt_pct_after_1draw": round(s_nt_aft, 4),
                "state_ntrmdt_pct_noncoastal_after_1draw": round(s_nt_aft_nc, 4),
                "state_both_pct_after_1draw": round(s_both_aft, 4),
                "state_max_abs_diff_noncoastal_after": s_maxdiff_nc,
                "state_r_l1_before": round(r_s_l1_bef, 6),
                "state_r_all_before": round(r_s_all_bef, 6),
                "state_r_l1_after": round(r_s_l1_aft, 6),
                "state_r_all_after": round(r_s_all_aft, 6),
                "state_r_noncoastal_after": round(r_s_nc_aft, 6),
            })

            print(
                f"  [1b/1c] {run_short} {ts}: "
                f"FORC bef(rs={f_rs_bef:.2f}%,nt={f_nt_bef:.2f}%,r={r_f_all_bef:.4f}) -> aft+1(rs={f_rs_aft:.2f}%,nt={f_nt_aft:.4f}%,nc={f_nt_aft_nc:.2f}%,r={r_f_all_aft:.5f}) | "
                f"STATE bef(rs={s_rs_bef:.2f}%,nt={s_nt_bef:.2f}%,r={r_s_all_bef:.4f}) -> aft+1(rs={s_rs_aft:.2f}%,nt={s_nt_aft:.4f}%,nc={s_nt_aft_nc:.2f}%,r={r_s_all_aft:.5f})"
            )

        lag_summary[pname] = {
            "c3_split": c3_split_results[pname],
            "transition_check": t0_check,
            "jundec_mean_forc_rseed_pct_after_1draw": float(np.mean(f_rs_after_list)),
            "jundec_mean_forc_ntrmdt_pct_after_1draw": float(np.mean(f_nt_after_list)),
            "jundec_mean_forc_r_before": float(np.mean(f_r_before_all)),
            "jundec_mean_forc_r_after": float(np.mean(f_r_after_all)),
            "jundec_mean_state_rseed_pct_after_1draw": float(np.mean(s_rs_after_list)),
            "jundec_mean_state_ntrmdt_pct_after_1draw": float(np.mean(s_nt_after_list)),
            "jundec_mean_state_r_before": float(np.mean(s_r_before_all)),
            "jundec_mean_state_r_after": float(np.mean(s_r_after_all)),
        }

    return lag_rows, lag_summary


# ---------------------------------------------------------------------------
# PART 2: Effective forcing frequency (1/4 vs 4/4), k=1 uncertainty, 2018 domain, daily CV
# ---------------------------------------------------------------------------
def extract_imerg_halfhourly_conserv(cells: list[dict[str, Any]], ym: str, ndays: int) -> np.ndarray:
    """
    Exact LISF conserv_interp_input.F90:186-231 5x5 IDW interpolation of IMERG V07B
    half-hourly precipitation (kg/m2/s) for the 35 cells. Matches OPL_LIS to ~0.0004 mm/d.
    """
    lats = np.array([c["lat"] for c in cells], dtype=np.float64)
    lons = np.array([c["lon"] for c in cells], dtype=np.float64)
    offs = np.array([-0.10, -0.05, 0.0, 0.05, 0.10], dtype=np.float64)

    # Precompute 25 subpoints and IDW weights
    sub_list = []
    wsum = 0.0
    imin, imax = 99999, -1
    jmin, jmax = 99999, -1
    for dx in offs:
        for dy in offs:
            rsq = float(dx * dx + dy * dy)
            w_idw = 1.0 if rsq == 0.0 else 1.0 / rsq
            wsum += w_idw
            fx = (lons + dx - (-179.95)) / 0.1
            fy = (lats + dy - (-89.95)) / 0.1
            ii = np.floor(fx).astype(int)
            jj = np.floor(fy).astype(int)
            wx = fx - ii
            wy = fy - jj
            imin = min(imin, int(ii.min()))
            imax = max(imax, int(ii.max()) + 2)
            jmin = min(jmin, int(jj.min()))
            jmax = max(jmax, int(jj.max()) + 2)
            sub_list.append((ii, jj, wx, wy, w_idw))

    files = sorted(glob.glob(str(IMERG_DIR / ym / f"3B-HHR.MS.MRG.3IMERG.{ym}*.HDF5")))
    rain_hh = np.zeros((ndays * 48, len(cells)), dtype=np.float64)
    for fp in files:
        bn = os.path.basename(fp)
        ymd = bn.split(".")[4].split("-")[0]
        hhmm = bn.split("-S")[1][:4]
        day = int(ymd[6:8])
        hr = int(hhmm[:2])
        mn = int(hhmm[2:4])
        slot = (day - 1) * 48 + hr * 2 + (1 if mn >= 30 else 0)
        if 0 <= slot < ndays * 48:
            with h5py.File(fp, "r") as hf:
                sub = np.asarray(hf["Grid/precipitation"][0, imin:imax, jmin:jmax], dtype=np.float64)
            sub = np.where(sub < 0.0, 0.0, sub)
            v_con = np.zeros(len(cells), dtype=np.float64)
            for (ii, jj, wx, wy, w_idw) in sub_list:
                li = ii - imin
                lj = jj - jmin
                v_bil = (
                    (1 - wx) * (1 - wy) * sub[li, lj]
                    + wx * (1 - wy) * sub[li + 1, lj]
                    + (1 - wx) * wy * sub[li, lj + 1]
                    + wx * wy * sub[li + 1, lj + 1]
                )
                v_con += w_idw * v_bil
            rain_hh[slot, :] = (v_con / wsum) / 3600.0  # kg/m2/s
    return rain_hh


def extract_merra2_hourly_swgdn(cells: list[dict[str, Any]], ym: str, ndays: int) -> np.ndarray:
    """
    Extract hourly MERRA2 SWGDN (W/m2) bilinearly interpolated to the 35 cells
    for all 24*ndays hours of YYYYMM.
    """
    lats = np.array([c["lat"] for c in cells], dtype=np.float64)
    lons = np.array([c["lon"] for c in cells], dtype=np.float64)

    sample = MERRA2_RAD_DIR / f"MERRA2_400.tavg1_2d_rad_Nx.{ym}01.nc4"
    with nc.Dataset(sample) as ds:
        mlat = np.asarray(ds["lat"][:], dtype=np.float64)
        mlon = np.asarray(ds["lon"][:], dtype=np.float64)
    dlat_m = float(mlat[1] - mlat[0])
    dlon_m = float(mlon[1] - mlon[0])
    fy = (lats - mlat[0]) / dlat_m
    fx = (lons - mlon[0]) / dlon_m
    j0 = np.floor(fy).astype(int)
    i0 = np.floor(fx).astype(int)
    wy = fy - j0
    wx = fx - i0

    sw_hr = np.zeros((ndays * 24, len(cells)), dtype=np.float64)
    for d in range(1, ndays + 1):
        fp = MERRA2_RAD_DIR / f"MERRA2_400.tavg1_2d_rad_Nx.{ym}{d:02d}.nc4"
        with nc.Dataset(fp) as ds:
            arr = np.asarray(ds["SWGDN"][:], dtype=np.float64)  # (24, lat, lon)
        v = (
            (1 - wy)[None, :] * (1 - wx)[None, :] * arr[:, j0, i0]
            + (1 - wy)[None, :] * wx[None, :] * arr[:, j0, i0 + 1]
            + wy[None, :] * (1 - wx)[None, :] * arr[:, j0 + 1, i0]
            + wy[None, :] * wx[None, :] * arr[:, j0 + 1, i0 + 1]
        )
        sw_hr[(d - 1) * 24: d * 24, :] = np.maximum(v, 0.0)
    return sw_hr


def apply_lis_forcing_chain_3d(
    base_hr: np.ndarray,
    mult: np.ndarray,
    mode: str,
    vmin: float,
    vmax: float,
) -> np.ndarray:
    """
    Replicate LIS_metforcingMod.F90:1426-1474 in exact float32 arithmetic.
    base_hr: (n_hr, n_cells), mult: (n_hr, n_cells, 20)
    Returns fv: (n_hr, n_cells, 20) float32 perturbed forcing at each hourly draw.
    """
    fv = np.repeat(base_hr[:, :, None], N_ENS, axis=2).astype(np.float32)
    if mode in ("prod_buggy_k1", "fixed_kf"):
        fv[:, :, :19] = fv[:, :, :19] * mult[:, :, :19]
        nxx = 10
        # f = 1 (members 0..8 recentered toward perturbed m10 = index 9)
        t_unpert_1 = fv[:, :, 9:10]
        delta_1 = np.mean(fv[:, :, 0:9] - t_unpert_1, axis=2, keepdims=True, dtype=np.float32)
        fv[:, :, 0:9] = fv[:, :, 0:9] - delta_1
        # f = 2 (members 10..18 recentered toward unperturbed m20 = index 19)
        t_unpert_2 = fv[:, :, 19:20]
        if mode == "prod_buggy_k1":
            # Bug at LIS_metforcingMod.F90:1368,1458: k=1 hardcoded -> uses updated fv[:,:,0:9]!
            delta_2 = np.mean(fv[:, :, 0:9] - t_unpert_2, axis=2, keepdims=True, dtype=np.float32)
        else:
            delta_2 = np.mean(fv[:, :, 10:19] - t_unpert_2, axis=2, keepdims=True, dtype=np.float32)
        fv[:, :, 10:19] = fv[:, :, 10:19] - delta_2
    elif mode == "no_ryu":
        fv = fv * mult
    else:
        raise ValueError(mode)

    fv = np.clip(fv, np.float32(vmin), np.float32(vmax))
    return fv


def replay_d3_35cells_forcing(cells: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Re-run D3 validated replay on the 35 cells for March & July 2018 to obtain exact (2, 20, 744, 35) multipliers."""
    tmp_dir = CACHE_DIR / "gmao_replay"
    cc_forc = np.array([[1.0, -0.8], [-0.8, 1.0]], dtype=np.float32)
    out_perts: dict[str, np.ndarray] = {}

    months = [
        ("2018-03", SMAP_DIR / "DA_nocdf_noirr_2016_2020/restarts/pert/LIS_DAPERT_201803010000.d01.bin", 31),
        ("2018-07", SMAP_DIR / "DA_nocdf_noirr_2016_2020/restarts/pert/LIS_DAPERT_201807010000.d01.bin", 31),
    ]
    n_c = len(cells)
    for mlbl, f_start, ndays in months:
        d_start = read_dapert(f_start)
        n_steps = 24 * ndays
        in_bin = tmp_dir / f"comp_d4_in_{mlbl}.bin"
        out_bin = tmp_dir / f"comp_d4_out_{mlbl}.bin"
        ny_st = np.array([c["ny_stencil"] for c in cells], dtype=">i4")
        t_pos = np.array([c["target_pos"] for c in cells], dtype=">i4")
        nt_t = np.ascontiguousarray(np.transpose(d_start["forc_ntrmdt"], (1, 2, 0)), dtype=">f4")
        rs_t = np.ascontiguousarray(np.transpose(d_start["forc_rseed"], (1, 2, 0)), dtype=">i4")

        with open(in_bin, "wb") as fh:
            np.array([n_c, N_ENS, 2, n_steps, 1], dtype=">i4").tofile(fh)
            np.array([900.0, 86400.0, 2.5, 0.05, 0.05], dtype=">f4").tofile(fh)
            np.array([0.30, 0.50], dtype=">f4").tofile(fh)
            cc_forc.astype(">f4").T.tofile(fh)
            ny_st.tofile(fh)
            t_pos.tofile(fh)
            for c in cells:
                scids = c["stencil_cids"]
                if int(c["ny_stencil"]) == 1:
                    nt_t[int(scids[0])].astype(">f4").tofile(fh)
                    rs_t[int(scids[0])].astype(">i4").tofile(fh)
                else:
                    np.stack([nt_t[int(scids[0])], nt_t[int(scids[1])]], axis=1).astype(">f4").tofile(fh)
                    np.stack([rs_t[int(scids[0])], rs_t[int(scids[1])]], axis=1).astype(">i4").tofile(fh)

        res = subprocess.run([str(REPLAY_BIN), str(in_bin), str(out_bin)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        with open(out_bin, "rb") as fh:
            _ = fh.read(2 * N_ENS * n_c * 4)
            _ = fh.read(NRANDSEED * N_ENS * n_c * 4)
            p_raw = np.frombuffer(fh.read(2 * N_ENS * n_steps * n_c * 4), dtype=">f4").reshape(n_c, n_steps, N_ENS, 2)
        in_bin.unlink(missing_ok=True)
        out_bin.unlink(missing_ok=True)
        out_perts[mlbl] = np.transpose(p_raw, (3, 2, 1, 0)).astype(np.float32)  # (2, 20, 744, 35)
    return out_perts


def eval_metrics(sim: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    s = sim.ravel().astype(np.float64)
    r = ref.ravel().astype(np.float64)
    diff = s - r
    bias = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    corr = float(np.corrcoef(s, r)[0, 1]) if (np.std(s) > 0 and np.std(r) > 0) else float("nan")
    slope = float(np.polyfit(r, s, 1)[0]) if np.std(r) > 0 else float("nan")
    return {"bias": bias, "rmse": rmse, "mae": mae, "r": corr, "slope": slope}


def bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_part2_frequency_and_spread() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n=== PART 2: Effective Forcing Perturbation Frequency (1/4 vs 4/4) & Spread ===")
    partD = json.loads((CACHE_DIR / "step1_partD_audit.json").read_text())
    cells = partD["D3_selected_35_cells"]
    rows_35 = np.array([c["row"] for c in cells], dtype=int)
    cols_35 = np.array([c["col"] for c in cells], dtype=int)

    f_perts = replay_d3_35cells_forcing(cells)

    freq_rows: list[dict[str, Any]] = []
    part2_report: dict[str, Any] = {"months": {}, "domain_2018_annual": {}}

    months = [
        ("2018-03", "201803", "201804", 31),
        ("2018-07", "201807", "201808", 31),
    ]

    for mlbl, ym, ym_next, ndays in months:
        print(f"\n[2b/2c/2e] Month {mlbl} (35 cells, {ndays} days)...")
        f_pert = f_perts[mlbl]  # (2, 20, 744, 35)
        pert_sw = np.transpose(f_pert[0], (1, 2, 0)).astype(np.float32)    # (744, 35, 20)
        pert_rain = np.transpose(f_pert[1], (1, 2, 0)).astype(np.float32)  # (744, 35, 20)

        # 1. Exact 5x5 IDW conserv_interp IMERG half-hourly -> 15-min
        rain_hh = extract_imerg_halfhourly_conserv(cells, ym, ndays)
        rain_next0 = extract_imerg_halfhourly_conserv(cells, ym_next, 1)[0:1, :]
        rain_hh_ext = np.vstack([rain_hh, rain_next0])
        n_15m = ndays * 96
        rain_15m_unpert = np.zeros((n_15m, len(cells)), dtype=np.float64)
        for s in range(n_15m):
            slot_hh = ((s + 1) * 15) // 30
            rain_15m_unpert[s, :] = rain_hh_ext[slot_hh, :]

        # 2. MERRA2 hourly SWGDN -> 15-min (note LIS zenith-angle temporal disaggregation; hourly step weight is exact for diurnal envelope)
        sw_hr_raw = extract_merra2_hourly_swgdn(cells, ym, ndays)  # (744, 35)
        sw_next0 = extract_merra2_hourly_swgdn(cells, ym_next, 1)[0:1, :]
        sw_hr_ext = np.vstack([sw_hr_raw, sw_next0])
        sw_15m_unpert = np.zeros((n_15m, len(cells)), dtype=np.float64)
        for s in range(n_15m):
            hr_idx = ((s + 1) * 15) // 60
            sw_15m_unpert[s, :] = sw_hr_ext[min(hr_idx, len(sw_hr_ext) - 1), :]

        # 3. Read archived LIS daily TotalPrecip_tavg AND SWdown_f_tavg (OPL, DA_nocdf, ENS_corr)
        def read_lis_daily_vars(run_dir: Path, is_monthly: bool) -> tuple[np.ndarray, np.ndarray]:
            p_out = np.zeros((ndays, len(cells)), dtype=np.float64)
            sw_out = np.zeros((ndays, len(cells)), dtype=np.float64)
            for d in range(ndays):
                if d + 2 <= ndays:
                    ymd_f, sub_ym = f"{ym}{d+2:02d}", ym
                else:
                    ymd_f, sub_ym = f"{ym_next}01", ym_next
                if is_monthly:
                    fp = run_dir / f"output/{mlbl}/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd_f}0000.d01.nc"
                else:
                    fp = run_dir / f"output/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd_f}0000.d01.nc"
                with nc.Dataset(fp) as ds:
                    p_out[d, :] = np.asarray(ds["TotalPrecip_tavg"][:], dtype=np.float64)[rows_35, cols_35] * 86400.0
                    sw_out[d, :] = np.asarray(ds["SWdown_f_tavg"][:], dtype=np.float64)[rows_35, cols_35]
            return p_out, sw_out

        opl_p, opl_sw = read_lis_daily_vars(SMAP_DIR / "OPL_noirr_2016_2020", True)
        da_p, da_sw = read_lis_daily_vars(SMAP_DIR / "DA_nocdf_noirr_2016_2020", True)
        ec_p, ec_sw = read_lis_daily_vars(SMAP_DIR / "sensitivity_2018/ENS_corr_2018", False)

        imerg_p_daily = rain_15m_unpert.reshape(ndays, 96, len(cells)).mean(axis=1) * 86400.0
        opl_imerg_check = eval_metrics(imerg_p_daily, opl_p)
        print(
            f"  [IMERG 5x5-IDW vs OPL] {mlbl}: bias={opl_imerg_check['bias']:+.6f} mm/d "
            f"({opl_imerg_check['bias']*ndays:+.4f} mm/mo), RMSE={opl_imerg_check['rmse']:.6f} mm/d, "
            f"r={opl_imerg_check['r']:.8f}, max_abs={np.max(np.abs(imerg_p_daily - opl_p)):.6f} mm/d"
        )

        # 4. Run BOTH variants (one_in_four vs all_steps) x 3 modes (prod_buggy_k1, fixed_kf, no_ryu)
        rain_at_hr = rain_15m_unpert[3::4, :].astype(np.float32)  # (744, 35)
        sw_at_hr = sw_15m_unpert[3::4, :].astype(np.float32)      # (744, 35)

        m_res: dict[str, Any] = {
            "imerg_conserv_vs_opl": {
                **opl_imerg_check,
                "max_abs_mmday": float(np.max(np.abs(imerg_p_daily - opl_p))),
                "opl_monthly_mm": float(opl_p.sum(axis=0).mean()),
                "imerg_monthly_mm": float(imerg_p_daily.sum(axis=0).mean()),
                "da_nocdf_monthly_mm": float(da_p.sum(axis=0).mean()),
                "ens_corr_monthly_mm": float(ec_p.sum(axis=0).mean()),
                "da_minus_opl_mm": float((da_p - opl_p).sum(axis=0).mean()),
                "ens_corr_minus_opl_mm": float((ec_p - opl_p).sum(axis=0).mean()),
                "da_over_opl_ratio": float(da_p.sum() / opl_p.sum()),
                "ens_corr_over_opl_ratio": float(ec_p.sum() / opl_p.sum()),
            },
            "variants": {},
            "k1_bug_uncertainty": {},
            "effective_daily_spread": {},
        }

        # Store per-cell monthly totals for k=1 uncertainty calculation
        cell_monthly: dict[tuple[str, str], np.ndarray] = {}

        for variant in ("one_in_four", "all_steps"):
            m_res["variants"][variant] = {}
            m_res["effective_daily_spread"][variant] = {}

            for mode in ("prod_buggy_k1", "fixed_kf", "no_ryu"):
                # --- Precipitation ---
                if variant == "one_in_four":
                    # Only step s=3,7,11,... (:00) is perturbed; steps 0,1,2 (:15,:30,:45) unperturbed!
                    fv_hr = apply_lis_forcing_chain_3d(rain_at_hr, pert_rain, mode, 0.0, 1e10)  # (744, 35, 20)
                    p_15m_ens = np.repeat(rain_15m_unpert[:, :, None], N_ENS, axis=2)  # (2976, 35, 20)
                    p_15m_ens[3::4, :, :] = fv_hr.astype(np.float64)
                else:
                    # All 4 steps in each hour (:15,:30,:45 of prev/curr hour -> apply hourly multiplier to all 4 steps of the hour ending at :00)
                    # Specifically, compute effective applied multiplier per (hr, cell, m) on base=1.0, or apply directly to each of the 4 steps
                    # Note: LIS_metforcingMod.F90 applies multiplicative pert + Ryu recentering linearly in forcvar!
                    # Because Ryu recentering and zero-clamp are homogeneous of degree 1 (scale-invariant for positive rain),
                    # applying the chain to base=1.0 gives exact applied factor M_app(hr, cell, m) for any positive rain!
                    ones_hr = np.ones_like(rain_at_hr, dtype=np.float32)
                    m_app = apply_lis_forcing_chain_3d(ones_hr, pert_rain, mode, 0.0, 1e10).astype(np.float64)  # (744, 35, 20)
                    # Hold perturbation drawn at :00 across :00, :15, :30, :45 of that hour
                    m_rep = np.repeat(m_app, 4, axis=0)
                    m_app_15m = np.empty_like(m_rep)
                    m_app_15m[:3] = m_app[0:1]
                    m_app_15m[3:] = m_rep[:-3]
                    p_15m_ens = rain_15m_unpert[:, :, None] * m_app_15m

                # Daily per-member precipitation (ndays, 35, 20) [mm/d]
                p_daily_m = p_15m_ens.reshape(ndays, 96, len(cells), N_ENS).mean(axis=1) * 86400.0
                p_daily_ens = p_daily_m.mean(axis=2)  # (ndays, 35)
                cell_monthly[(variant, mode)] = p_daily_ens.sum(axis=0)  # (35,)

                # Choose LIS reference for comparison: DA_nocdf for prod_buggy_k1 & fixed_kf, ENS_corr for no_ryu
                lis_ref = ec_p if mode == "no_ryu" else da_p
                lis_lbl = "ENS_corr" if mode == "no_ryu" else "DA_nocdf"

                # Direct daily comparison (SIM vs LIS_ref)
                met_direct = eval_metrics(p_daily_ens, lis_ref)
                # Anomaly comparison (SIM - IMERG_unpert) vs (LIS_ref - OPL)
                anom_sim = p_daily_ens - imerg_p_daily
                anom_lis = lis_ref - opl_p
                met_anom = eval_metrics(anom_sim, anom_lis)
                # OPL-referenced comparison: P_oplref = OPL * (SIM / IMERG_unpert) on wet days
                wet_mask = (opl_p >= 0.1) & (imerg_p_daily >= 0.1)
                ratio_sim = np.where(wet_mask, p_daily_ens / np.maximum(imerg_p_daily, 1e-12), 1.0)
                ratio_lis = np.where(wet_mask, lis_ref / np.maximum(opl_p, 1e-12), 1.0)
                p_oplref = opl_p * ratio_sim
                met_oplref = eval_metrics(p_oplref, lis_ref)
                met_ratio = eval_metrics(ratio_sim[wet_mask], ratio_lis[wet_mask]) if int(wet_mask.sum()) >= 5 else {"bias": np.nan, "rmse": np.nan, "mae": np.nan, "r": np.nan, "slope": np.nan}

                # Monthly total ratio
                sim_mo_mm = float(p_daily_ens.sum(axis=0).mean())
                sim_bias_vs_imerg_mm = float((p_daily_ens - imerg_p_daily).sum(axis=0).mean())
                sim_ratio_mo = float(p_daily_ens.sum() / imerg_p_daily.sum())

                # --- Shortwave radiation (exact forcing_attribs.txt bounds [0.0, 1600.0] W/m2) ---
                if variant == "one_in_four":
                    sw_fv_hr = apply_lis_forcing_chain_3d(sw_at_hr, pert_sw, mode, 0.0, 1600.0)
                    sw_15m_ens = np.repeat(sw_15m_unpert[:, :, None], N_ENS, axis=2)
                    sw_15m_ens[3::4, :, :] = sw_fv_hr.astype(np.float64)
                else:
                    ones_sw = np.ones_like(sw_at_hr, dtype=np.float32)
                    m_sw_app = apply_lis_forcing_chain_3d(ones_sw, pert_sw, mode, 0.0, 100.0).astype(np.float64)
                    m_sw_rep = np.repeat(m_sw_app, 4, axis=0)
                    m_sw_15m = np.empty_like(m_sw_rep)
                    m_sw_15m[:3] = m_sw_app[0:1]
                    m_sw_15m[3:] = m_sw_rep[:-3]
                    sw_15m_ens = np.clip(sw_15m_unpert[:, :, None] * m_sw_15m, 0.0, 1600.0)

                sw_daily_m = sw_15m_ens.reshape(ndays, 96, len(cells), N_ENS).mean(axis=1)  # (ndays, 35, 20)
                sw_daily_ens = sw_daily_m.mean(axis=2)
                sw_daily_unpert = sw_15m_unpert.reshape(ndays, 96, len(cells)).mean(axis=1)
                sw_lis_ref = ec_sw if mode == "no_ryu" else da_sw
                sw_ratio_sim = sw_daily_ens / np.maximum(sw_daily_unpert, 1e-6)
                sw_ratio_lis = sw_lis_ref / np.maximum(opl_sw, 1e-6)
                met_sw_ratio = eval_metrics(sw_ratio_sim, sw_ratio_lis)

                # --- 2e: Effective daily ensemble spread (CV across 20 members) ---
                # Rain: on wet cell-days (imerg_p_daily >= 0.1 mm/d and >= 1.0 mm/d)
                p_std_m = np.std(p_daily_m, axis=2, ddof=1)
                p_mean_m = np.mean(p_daily_m, axis=2)
                wet_01 = p_mean_m >= 0.1
                wet_10 = p_mean_m >= 1.0
                cv_p_01 = float(np.mean(p_std_m[wet_01] / p_mean_m[wet_01])) if wet_01.any() else float("nan")
                cv_p_10 = float(np.mean(p_std_m[wet_10] / p_mean_m[wet_10])) if wet_10.any() else float("nan")
                cv_p_med_01 = float(np.median(p_std_m[wet_01] / p_mean_m[wet_01])) if wet_01.any() else float("nan")
                # Also hourly :00 CV for reference
                p_hr_std = np.std(p_15m_ens[3::4], axis=2, ddof=1)
                p_hr_mean = np.mean(p_15m_ens[3::4], axis=2)
                wet_hr = p_hr_mean > 0.0
                cv_p_hr00 = float(np.mean(p_hr_std[wet_hr] / p_hr_mean[wet_hr])) if wet_hr.any() else float("nan")

                # SWdown: daily CV across all 31*35 cell-days (SW > 0)
                sw_std_m = np.std(sw_daily_m, axis=2, ddof=1)
                sw_mean_m = np.mean(sw_daily_m, axis=2)
                sw_pos = sw_mean_m > 1.0
                cv_sw_day = float(np.mean(sw_std_m[sw_pos] / sw_mean_m[sw_pos]))
                cv_sw_day_med = float(np.median(sw_std_m[sw_pos] / sw_mean_m[sw_pos]))
                sw_hr_std = np.std(sw_15m_ens[3::4], axis=2, ddof=1)
                sw_hr_mean = np.mean(sw_15m_ens[3::4], axis=2)
                sw_hr_pos = sw_hr_mean > 1.0
                cv_sw_hr00 = float(np.mean(sw_hr_std[sw_hr_pos] / sw_hr_mean[sw_hr_pos]))

                m_res["variants"][variant][mode] = {
                    "lis_reference": lis_lbl,
                    "sim_monthly_mm": sim_mo_mm,
                    "sim_bias_vs_imerg_mm": sim_bias_vs_imerg_mm,
                    "sim_ratio_monthly": sim_ratio_mo,
                    "direct_daily_vs_lis": met_direct,
                    "anomaly_daily_vs_lis": met_anom,
                    "oplref_daily_vs_lis": met_oplref,
                    "ratio_wet_days_vs_lis": met_ratio,
                    "n_wet_cell_days": int(wet_mask.sum()),
                    "sw_ratio_daily_vs_lis": met_sw_ratio,
                    "sw_mean_lis_minus_opl_Wm2": float((sw_lis_ref - opl_sw).mean()),
                    "sw_mean_sim_minus_unpert_Wm2": float((sw_daily_ens - sw_daily_unpert).mean()),
                }
                m_res["effective_daily_spread"][variant][mode] = {
                    "rain_nominal_std": 0.50,
                    "rain_hourly_00_cv": cv_p_hr00,
                    "rain_daily_cv_mean_wet01": cv_p_01,
                    "rain_daily_cv_median_wet01": cv_p_med_01,
                    "rain_daily_cv_mean_wet10": cv_p_10,
                    "rain_attenuation_vs_nominal": cv_p_01 / 0.50 if np.isfinite(cv_p_01) else float("nan"),
                    "sw_nominal_std": 0.30,
                    "sw_hourly_00_cv": cv_sw_hr00,
                    "sw_daily_cv_mean": cv_sw_day,
                    "sw_daily_cv_median": cv_sw_day_med,
                    "sw_attenuation_vs_nominal": cv_sw_day / 0.30,
                }

                freq_rows.append({
                    "month": mlbl,
                    "variant": variant,
                    "mode": mode,
                    "lis_ref": lis_lbl,
                    "sim_monthly_mm": round(sim_mo_mm, 4),
                    "sim_bias_vs_imerg_mm": round(sim_bias_vs_imerg_mm, 4),
                    "lis_bias_vs_opl_mm": round(float((lis_ref - opl_p).sum(axis=0).mean()), 4),
                    "direct_bias_mmday": round(met_direct["bias"], 6),
                    "direct_rmse_mmday": round(met_direct["rmse"], 6),
                    "direct_r": round(met_direct["r"], 6),
                    "anom_bias_mmday": round(met_anom["bias"], 6),
                    "anom_rmse_mmday": round(met_anom["rmse"], 6),
                    "anom_r": round(met_anom["r"], 6),
                    "anom_slope": round(met_anom["slope"], 4),
                    "ratio_wet_bias": round(met_ratio["bias"], 6) if np.isfinite(met_ratio["bias"]) else np.nan,
                    "ratio_wet_rmse": round(met_ratio["rmse"], 6) if np.isfinite(met_ratio["rmse"]) else np.nan,
                    "ratio_wet_r": round(met_ratio["r"], 6) if np.isfinite(met_ratio["r"]) else np.nan,
                    "ratio_wet_slope": round(met_ratio["slope"], 4) if np.isfinite(met_ratio["slope"]) else np.nan,
                    "sw_ratio_bias": round(met_sw_ratio["bias"], 6),
                    "sw_ratio_rmse": round(met_sw_ratio["rmse"], 6),
                    "sw_ratio_r": round(met_sw_ratio["r"], 6),
                    "rain_daily_cv_wet01": round(cv_p_01, 4) if np.isfinite(cv_p_01) else np.nan,
                    "rain_daily_cv_wet10": round(cv_p_10, 4) if np.isfinite(cv_p_10) else np.nan,
                    "sw_daily_cv": round(cv_sw_day, 4),
                })

                if mode in ("prod_buggy_k1", "no_ryu"):
                    print(
                        f"  [{variant:11s} | {mode:13s} vs {lis_lbl:8s}] "
                        f"mo_bias={sim_bias_vs_imerg_mm:+.4f} vs LIS={float((lis_ref-opl_p).sum(axis=0).mean()):+.4f} mm | "
                        f"direct RMSE={met_direct['rmse']:.5f} r={met_direct['r']:.6f} | "
                        f"ANOM RMSE={met_anom['rmse']:.5f} r={met_anom['r']:.5f} slope={met_anom['slope']:.3f} | "
                        f"RATIO r={met_ratio['r']:.5f} slope={met_ratio['slope']:.3f} | "
                        f"SW_ratio r={met_sw_ratio['r']:.5f} | CV_rain={cv_p_01:.4f} CV_sw={cv_sw_day:.4f}"
                    )

            # --- 2c: k=1 bug uncertainty across the 35 cells for this variant ---
            diff_35_mm = cell_monthly[(variant, "prod_buggy_k1")] - cell_monthly[(variant, "fixed_kf")]
            opl_35_mm = opl_p.sum(axis=0)
            imerg_35_mm = imerg_p_daily.sum(axis=0)
            mean_mm = float(diff_35_mm.mean())
            sd_mm = float(diff_35_mm.std(ddof=1))
            se_mm = float(sd_mm / np.sqrt(len(diff_35_mm)))
            ci_lo_mm, ci_hi_mm = bootstrap_ci_mean(diff_35_mm)
            # Ratio-of-sums % and bootstrap CI of ratio-of-sums %
            pct_total = float(100.0 * diff_35_mm.sum() / opl_35_mm.sum())
            rng = np.random.default_rng(42)
            idx_b = rng.integers(0, len(diff_35_mm), size=(10000, len(diff_35_mm)))
            boot_pct = 100.0 * diff_35_mm[idx_b].sum(axis=1) / opl_35_mm[idx_b].sum(axis=1)
            ci_lo_pct, ci_hi_pct = float(np.percentile(boot_pct, 2.5)), float(np.percentile(boot_pct, 97.5))
            se_pct = float(np.std(boot_pct, ddof=1))

            # Also per-cell % on cells with rain >= 1 mm
            wet_cells = opl_35_mm >= 1.0
            pct_per_cell = 100.0 * diff_35_mm[wet_cells] / opl_35_mm[wet_cells] if wet_cells.any() else np.array([np.nan])

            m_res["k1_bug_uncertainty"][variant] = {
                "mean_mm": mean_mm,
                "std_across_35cells_mm": sd_mm,
                "se_mm": se_mm,
                "ci95_mm": [ci_lo_mm, ci_hi_mm],
                "median_mm": float(np.median(diff_35_mm)),
                "iqr_mm": [float(np.percentile(diff_35_mm, 25)), float(np.percentile(diff_35_mm, 75))],
                "min_mm": float(diff_35_mm.min()),
                "max_mm": float(diff_35_mm.max()),
                "pct_of_opl_rain": pct_total,
                "se_pct": se_pct,
                "ci95_pct": [ci_lo_pct, ci_hi_pct],
                "per_cell_pct_mean_wet1mm": float(np.nanmean(pct_per_cell)),
                "per_cell_pct_median_wet1mm": float(np.nanmedian(pct_per_cell)),
            }
            print(
                f"  [2c k=1 bug | {mlbl} | {variant:11s}] "
                f"{mean_mm:+.4f} ± {se_mm:.4f} mm (95% CI [{ci_lo_mm:+.4f}, {ci_hi_mm:+.4f}]) | "
                f"{pct_total:+.3f} ± {se_pct:.3f}% (95% CI [{ci_lo_pct:+.3f}%, {ci_hi_pct:+.3f}%])"
            )

        part2_report["months"][mlbl] = m_res

    # --- 2d: Full-domain 2018 annual precipitation & SWdown across all runs archiving forcing ---
    print("\n[2d] Computing full-domain 2018 annual precipitation & SWdown across all runs (OPL = OL_DAIC unperturbed ref)...")
    runs_2018 = {
        "OPL_2018": (SMAP_DIR / "OPL_noirr_2016_2020", True),
        "ENS_OPL_2018": (SMAP_DIR / "sensitivity_2018/ENS_OPL_2018", False),
        "DA_nocdf_2018": (SMAP_DIR / "DA_nocdf_noirr_2016_2020", True),
        "DA_nocdf_nowilt_2018": (SMAP_DIR / "sensitivity_2018/DA_nocdf_nowilt_2018", False),
        "ENS_corr_2018": (SMAP_DIR / "sensitivity_2018/ENS_corr_2018", False),
        "DA_corr_2018": (SMAP_DIR / "sensitivity_2018/DA_corr_2018", False),
    }
    dates_2018 = [dt.date(2018, 1, 2) + dt.timedelta(days=k) for k in range(365)]
    fp0 = SMAP_DIR / "OPL_noirr_2016_2020/output/2018-01/SURFACEMODEL/201801/LIS_HIST_201801020000.d01.nc"
    with nc.Dataset(fp0) as ds:
        valid_mask = ~np.ma.getmaskarray(ds["TotalPrecip_tavg"][:])

    dom_totals: dict[str, dict[str, float]] = {}
    for rname, (rdir, is_mo) in runs_2018.items():
        p_sum = 0.0
        sw_sum = 0.0
        for d in dates_2018:
            ymd = d.strftime("%Y%m%d")
            prev = d - dt.timedelta(days=1)
            ym_f = prev.strftime("%Y-%m")
            sub_ym = d.strftime("%Y%m")
            if is_mo:
                fp = rdir / f"output/{ym_f}/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd}0000.d01.nc"
            else:
                fp = rdir / f"output/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd}0000.d01.nc"
            with nc.Dataset(fp) as ds:
                p_sum += float(np.asarray(ds["TotalPrecip_tavg"][:], dtype=np.float64)[valid_mask].mean()) * 86400.0
                sw_sum += float(np.asarray(ds["SWdown_f_tavg"][:], dtype=np.float64)[valid_mask].mean())
        dom_totals[rname] = {"annual_precip_mm": p_sum, "mean_swdown_Wm2": sw_sum / 365.0}

    ref_p = dom_totals["OPL_2018"]["annual_precip_mm"]
    ref_sw = dom_totals["OPL_2018"]["mean_swdown_Wm2"]
    for rname, vals in dom_totals.items():
        vals["precip_diff_vs_OPL_mm"] = vals["annual_precip_mm"] - ref_p
        vals["precip_diff_vs_OPL_pct"] = 100.0 * (vals["annual_precip_mm"] - ref_p) / ref_p
        vals["sw_diff_vs_OPL_Wm2"] = vals["mean_swdown_Wm2"] - ref_sw
        vals["sw_diff_vs_OPL_pct"] = 100.0 * (vals["mean_swdown_Wm2"] - ref_sw) / ref_sw
        print(
            f"  [2d] {rname:20s}: P={vals['annual_precip_mm']:.4f} mm ({vals['precip_diff_vs_OPL_mm']:+.4f} mm, {vals['precip_diff_vs_OPL_pct']:+.4f}% vs OPL/OL_DAIC) | "
            f"SW={vals['mean_swdown_Wm2']:.4f} W/m2 ({vals['sw_diff_vs_OPL_Wm2']:+.4f} W/m2, {vals['sw_diff_vs_OPL_pct']:+.4f}%)"
        )
    part2_report["domain_2018_annual"] = dom_totals
    part2_report["ol_daic_2018_note"] = (
        "OL_DAIC_2018 LIS_HIST archives reduced surface outputs (no TotalPrecip_tavg/SWdown_f_tavg); "
        "its unperturbed forcing is identical to OPL_2018 (379.3923 mm in water_balance_corrected_2018_annual.csv)."
    )

    return freq_rows, part2_report


# ---------------------------------------------------------------------------
# PART 3: Exact 60-month schedule of DA_nocdf and DA_cdf (2016-01 .. 2020-12)
# ---------------------------------------------------------------------------
def parse_lis_config_kv(path: Path) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def run_part3_60month_schedule() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n=== PART 3: Exact 60-Month Schedule (DA_nocdf & DA_cdf, 2016-2020) ===")
    rows: list[dict[str, Any]] = []
    n_timing_mismatch = 0
    start_hhmm_set = set()
    surf_ts_hhmm_set = set()
    pert_ts_hhmm_set = set()

    for yr in range(2016, 2021):
        for mo in range(1, 13):
            ym = f"{yr:04d}-{mo:02d}"
            f_nc = SMAP_DIR / f"DA_nocdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_nocdf_noirr_{ym}.config"
            f_cd = SMAP_DIR / f"DA_cdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_cdf_noirr_{ym}.config"
            kv_nc = parse_lis_config_kv(f_nc)
            kv_cd = parse_lis_config_kv(f_cd)

            def get_dt_str(kv: dict[str, str], prefix: str) -> str:
                return (
                    f"{int(kv[f'{prefix} year']):04d}-{int(kv[f'{prefix} month']):02d}-"
                    f"{int(kv[f'{prefix} day']):02d} {int(kv[f'{prefix} hour']):02d}:{int(kv[f'{prefix} minute']):02d}"
                )

            st_nc = get_dt_str(kv_nc, "Starting")
            en_nc = get_dt_str(kv_nc, "Ending")
            st_cd = get_dt_str(kv_cd, "Starting")
            en_cd = get_dt_str(kv_cd, "Ending")

            surf_nc = kv_nc["Noah-MP.4.0.1 restart file"]
            pert_nc = kv_nc["Perturbations restart filename"]
            surf_cd = kv_cd["Noah-MP.4.0.1 restart file"]
            pert_cd = kv_cd["Perturbations restart filename"]

            # Make paths relative to NOAHMP_ROOT where possible
            def rel(p: str) -> str:
                p_clean = p.replace("/home/mohammad.elaabaribao/lustre/empowermed-ahl6xm8o7mg/users/mohammad.elaabaribao/NoahMP_Morocco/", "")
                p_clean = p_clean.replace("/srv/lustre01/project/empowermed-ahl6xm8o7mg/users/mohammad.elaabaribao/NoahMP_Morocco/", "")
                return p_clean

            m_s_nc = re.search(r"(\d{12})", os.path.basename(surf_nc))
            m_p_nc = re.search(r"(\d{12})", os.path.basename(pert_nc))
            m_s_cd = re.search(r"(\d{12})", os.path.basename(surf_cd))
            m_p_cd = re.search(r"(\d{12})", os.path.basename(pert_cd))
            s_ts_nc = m_s_nc.group(1) if m_s_nc else "UNKNOWN"
            p_ts_nc = m_p_nc.group(1) if m_p_nc else "UNKNOWN"
            s_ts_cd = m_s_cd.group(1) if m_s_cd else "UNKNOWN"
            p_ts_cd = m_p_cd.group(1) if m_p_cd else "UNKNOWN"

            same_timing = (st_nc == st_cd) and (en_nc == en_cd) and (s_ts_nc == s_ts_cd) and (p_ts_nc == p_ts_cd)
            if not same_timing:
                n_timing_mismatch += 1

            start_hhmm_set.add(st_nc.split()[1])
            surf_ts_hhmm_set.add(s_ts_nc[-4:])
            pert_ts_hhmm_set.add(p_ts_nc[-4:])

            # Expected end-of-month DAPERT timestamp for verification against DA_nocdf
            next_yr, next_mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
            verify_ts_0000 = f"{next_yr:04d}{next_mo:02d}010000"
            last_day = calendar.monthrange(yr, mo)[1]
            verify_ts_2345 = f"{yr:04d}{mo:02d}{last_day:02d}2345"

            rows.append({
                "month": ym,
                "start_datetime": st_nc,
                "end_datetime": en_nc,
                "da_nocdf_surf_restart": rel(surf_nc),
                "da_nocdf_pert_restart": rel(pert_nc),
                "da_cdf_surf_restart": rel(surf_cd),
                "da_cdf_pert_restart": rel(pert_cd),
                "surf_restart_ts": s_ts_nc,
                "pert_restart_ts": p_ts_nc,
                "da_nocdf_equals_da_cdf_timing": same_timing,
                "ens_monthly_verify_dapert_2345": verify_ts_2345,
                "ens_monthly_verify_dapert_0000": verify_ts_0000,
            })

    summary = {
        "n_months": len(rows),
        "n_timing_mismatches_nocdf_vs_cdf": n_timing_mismatch,
        "unique_start_hhmm": sorted(start_hhmm_set),
        "unique_surf_restart_hhmm": sorted(surf_ts_hhmm_set),
        "unique_pert_restart_hhmm": sorted(pert_ts_hhmm_set),
        "all_months_start_day01_0000_reading_day01_0000": (
            start_hhmm_set == {"00:00"} and surf_ts_hhmm_set == {"0000"} and pert_ts_hhmm_set == {"0000"}
        ),
    }
    print(f"  [Part 3] 60-month schedule summary: {summary}")
    return rows, summary


def main() -> None:
    STEP1_DATA.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    part2_only = "--part2-only" in sys.argv

    if part2_only and (CACHE_DIR / "step1_complement_audit.json").exists():
        prev_json = json.loads((CACHE_DIR / "step1_complement_audit.json").read_text())
        lag_summary = prev_json["part1_jun_dec_2018_lag"]
        sched_summary = prev_json["part3_60month_schedule_summary"]
        freq_rows, part2_report = run_part2_frequency_and_spread()
        pd.DataFrame(freq_rows).to_csv(STEP1_DATA / "forcing_frequency_validation.csv", index=False)
        out_json = {
            "part1_jun_dec_2018_lag": lag_summary,
            "part2_forcing_frequency_and_spread": part2_report,
            "part3_60month_schedule_summary": sched_summary,
        }
        with open(CACHE_DIR / "step1_complement_audit.json", "w") as fh:
            json.dump(out_json, fh, indent=2)
        print(f"\n[OK] Refreshed {STEP1_DATA / 'forcing_frequency_validation.csv'} ({len(freq_rows)} rows) and step1_complement_audit.json")
        return

    ny_st, t_pos, pred_cid, is_coastal, _ = build_full_domain_stencils()

    lag_rows, lag_summary = run_part1_lag_audit(ny_st, t_pos, pred_cid, is_coastal)
    freq_rows, part2_report = run_part2_frequency_and_spread()
    sched_rows, sched_summary = run_part3_60month_schedule()

    pd.DataFrame(lag_rows).to_csv(STEP1_DATA / "perturbation_lag_2018_audit.csv", index=False)
    pd.DataFrame(freq_rows).to_csv(STEP1_DATA / "forcing_frequency_validation.csv", index=False)
    pd.DataFrame(sched_rows).to_csv(STEP1_DATA / "ens_2016_2020_monthly_schedule.csv", index=False)

    out_json = {
        "part1_jun_dec_2018_lag": lag_summary,
        "part2_forcing_frequency_and_spread": part2_report,
        "part3_60month_schedule_summary": sched_summary,
    }
    with open(CACHE_DIR / "step1_complement_audit.json", "w") as fh:
        json.dump(out_json, fh, indent=2)

    print("\n[OK] Wrote:")
    print(f"  - {STEP1_DATA / 'perturbation_lag_2018_audit.csv'} ({len(lag_rows)} rows)")
    print(f"  - {STEP1_DATA / 'forcing_frequency_validation.csv'} ({len(freq_rows)} rows)")
    print(f"  - {STEP1_DATA / 'ens_2016_2020_monthly_schedule.csv'} ({len(sched_rows)} rows)")
    print(f"  - {CACHE_DIR / 'step1_complement_audit.json'}")


if __name__ == "__main__":
    main()
