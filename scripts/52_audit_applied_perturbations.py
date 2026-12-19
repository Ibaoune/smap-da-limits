#!/usr/bin/env python3
"""
Audit generated vs applied perturbations (March 2018 mech_diag logs + standalone GMAO replay, Step 1 - Part D).

Description:
    D2: Parses all 32 MPI mech_diag.*.txt logs for the instrumented March 2018 runs
        (diag_mech/ENS_STATE_201803, ENS_STATE_201803_noRyu, ENS_FORC_201803,
        ENS_FORC_201803_noRyu, DA_nocdf_201803_diag, DA_cdf_201803_diag, DA_corr_201803_diag),
        computing per-3h-step distributions (mean, std, quantiles p05/p25/p50/p75/p95,
        monthly totals) of w_pert, w_ryu, w_qc, w_mid, w_rec, and w_incr stratified by
        soil layer, soil texture, and initial surface soil moisture class.
    D3: Executes the standalone Fortran offline GMAO perturbation generator
        (results/caches/gmao_replay/replay_gmao_driver, compiled WITHOUT LIS from
        unmodified LISF 7.5 routines) on 35 selected cells (5 per texture across all 7
        NorthMor textures) for March 2018 and July 2018 (forcing 1hr and state 3hr),
        and performs mandatory bit-for-bit validation of end-of-month (rseed, ntrmdt)
        against archived LIS_DAPERT_*.bin.
    D4: If D3 validates exactly, reproduces the full LIS_metforcingMod.F90 forcing
        chain (multiplication, Ryu recentering with buggy k=1 vs fixed k=f, no-Ryu,
        and [0.0, 1.0] bounds) on the 35 cells using exact raw GPM IMERG V07B half-hourly
        rainfall bilinearly interpolated to NorthMor; reports generated vs applied
        perturbations per member (1..20) and for groups 1-10 vs 11-20; validates daily
        ensemble-mean precipitation against LIS TotalPrecip_tavg; and quantifies the
        exact impact of the k=1 indexing bug.
Inputs:
    configs/paths.yaml -> NOAHMP_ROOT (read-only); results/caches/gmao_replay/replay_gmao_driver.
Outputs:
    manuscript/data/step1/applied_vs_generated_perturbations.csv
    results/caches/step1_partD_audit.json
Usage:
    python scripts/52_audit_applied_perturbations.py
Dependencies:
    numpy, pandas, netCDF4, h5py; Python standard library; internal module smap_da_limits.paths.
Author: M. El Aabaribaoune (@um6p)
Created: 2026-12-19    Last modified: 2026-12-19
"""

from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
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
REPLAY_DIR = CACHE_DIR / "gmao_replay"
REPLAY_BIN = REPLAY_DIR / "replay_gmao_driver"

LIS_INPUT = PATHS.input_key("lis_input")
IMERG_DIR = PATHS.input_key("imerg_raw_dir")
DIAG_BASE = NM / "smap_assimilation_2016_2020/sensitivity_2018/diag_mech"

N_CELLS = 16030
N_ENS = 20
N_TILES = N_CELLS * N_ENS
NRANDSEED = 35
REC_BYTES = N_TILES * 4

TEXTURE_NAMES = {
    1: "Sand", 3: "Sandy Loam", 4: "Silt Loam", 6: "Loam",
    7: "Sandy Clay Loam", 9: "Clay Loam", 12: "Clay",
}
THETA1_EDGES = [0.0, 0.05, 0.10, 0.20, 1.0]
THETA1_LABELS = ["<0.05", "0.05-0.10", "0.10-0.20", ">=0.20"]


# ---------------------------------------------------------------------------
# D2: Parallel parser for mech_diag.*.txt logs
# ---------------------------------------------------------------------------
def _parse_single_mech_file(args: tuple[str, int, int, np.ndarray]) -> dict[str, Any]:
    """Parse one processor's mech_diag.XXXX.txt mapping (rank, col_loc, row_loc) -> global cell_idx."""
    fpath, col0, row0, cell_id_2d = args
    pert_vals = []   # (cell_idx, w_pert[4], w_ryu[4]) averaged over f=1,2
    qc_vals = []     # (cell_idx, w_qc_L1, n_low, n_high)
    setp_vals = []   # (cell_idx, w_mid[4], w_rec[4], n_inv, n_mid, n_iter)
    setd_vals = []   # (cell_idx, w_mid[4], w_incr[4], n_inv, n_mid)

    pending_pert: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}

    with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 12:
                continue
            tag = parts[6]
            c_loc = int(parts[8])
            r_loc = int(parts[9])
            cid = int(cell_id_2d[row0 + r_loc - 1, col0 + c_loc - 1])
            if cid < 0:
                continue
            if tag == "PERT":
                vals = (
                    float(parts[10]), float(parts[11]), float(parts[12]), float(parts[13]),
                    float(parts[14]), float(parts[15]), float(parts[16]), float(parts[17]),
                )
                if cid in pending_pert:
                    p0 = pending_pert.pop(cid)
                    pert_vals.append((
                        cid,
                        0.5 * (p0[0] + vals[0]), 0.5 * (p0[1] + vals[1]),
                        0.5 * (p0[2] + vals[2]), 0.5 * (p0[3] + vals[3]),
                        0.5 * (p0[4] + vals[4]), 0.5 * (p0[5] + vals[5]),
                        0.5 * (p0[6] + vals[6]), 0.5 * (p0[7] + vals[7]),
                    ))
                else:
                    pending_pert[cid] = vals
            elif tag == "QCSM":
                qc_vals.append((cid, float(parts[12]), int(parts[10]), int(parts[11])))
            elif tag in ("SETM", "SETP"):
                setp_vals.append((
                    cid,
                    float(parts[12]), float(parts[13]), float(parts[14]), float(parts[15]),
                    float(parts[17]), float(parts[18]), float(parts[19]), float(parts[20]),
                    int(parts[10]), int(parts[11]), int(parts[16]),
                ))
            elif tag == "SETD":
                setd_vals.append((
                    cid,
                    float(parts[12]), float(parts[13]), float(parts[14]), float(parts[15]),
                    float(parts[16]), float(parts[17]), float(parts[18]), float(parts[19]),
                    int(parts[10]), int(parts[11]),
                ))

    return {
        "pert": np.array(pert_vals, dtype=np.float32) if pert_vals else np.empty((0, 9), dtype=np.float32),
        "qc": np.array(qc_vals, dtype=np.float32) if qc_vals else np.empty((0, 4), dtype=np.float32),
        "setp": np.array(setp_vals, dtype=np.float32) if setp_vals else np.empty((0, 12), dtype=np.float32),
        "setd": np.array(setd_vals, dtype=np.float32) if setd_vals else np.empty((0, 11), dtype=np.float32),
    }


def _summarize_1d(arr: np.ndarray, n_cells_group: int) -> dict[str, float]:
    if arr.size == 0 or n_cells_group == 0:
        return {
            "n_records": 0, "mean_3h_mm": 0.0, "std_3h_mm": 0.0,
            "p05_3h_mm": 0.0, "p25_3h_mm": 0.0, "p50_3h_mm": 0.0,
            "p75_3h_mm": 0.0, "p95_3h_mm": 0.0, "min_3h_mm": 0.0, "max_3h_mm": 0.0,
            "monthly_sum_mm": 0.0, "frac_nonzero_pct": 0.0,
        }
    q05, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "n_records": int(arr.size),
        "mean_3h_mm": float(np.mean(arr, dtype=np.float64)),
        "std_3h_mm": float(np.std(arr, dtype=np.float64)),
        "p05_3h_mm": float(q05),
        "p25_3h_mm": float(q25),
        "p50_3h_mm": float(q50),
        "p75_3h_mm": float(q75),
        "p95_3h_mm": float(q95),
        "min_3h_mm": float(np.min(arr)),
        "max_3h_mm": float(np.max(arr)),
        "monthly_sum_mm": float(np.sum(arr, dtype=np.float64) / n_cells_group),
        "frac_nonzero_pct": float(100.0 * np.mean(np.abs(arr) > 1e-12)),
    }


def run_d2_mech_diag() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("[D2] Loading static texture, MPI rank bounds, & initial March 2018 theta1 classification...")
    with nc.Dataset(LIS_INPUT) as ds:
        tex_2d = np.argmax(np.asarray(ds["TEXTURE"][:]), axis=0) + 1
    rst_ens_feb = NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018/output/SURFACEMODEL/201802/LIS_RST_NOAHMP401_201802282345.d01.nc"
    with nc.Dataset(rst_ens_feb) as ds:
        lat_t = np.asarray(ds["lat"][::20], dtype=np.float64)
        lon_t = np.asarray(ds["lon"][::20], dtype=np.float64)
        smc1_ens = np.asarray(ds["SMC"][0, 19::20], dtype=np.float64)  # member 20 (consistent with script 08)

    r_idx = np.rint((lat_t - 30.0) / 0.05).astype(int)
    c_idx = np.rint((lon_t - (-10.0)) / 0.05).astype(int)
    cell_id_2d = np.full((121, 181), -1, dtype=np.int32)
    cell_id_2d[r_idx, c_idx] = np.arange(N_CELLS, dtype=np.int32)

    tex_by_cid = tex_2d[r_idx, c_idx].astype(np.int32)
    smc_cls_by_cid = np.digitize(smc1_ens, THETA1_EDGES[1:-1]).astype(np.int32)  # 0..3

    # Exact MPI rank origins (col0, row0) from ENS_STATE_201803/logs/lislog_ENS_STATE_201803.XXXX
    rank_origins: dict[int, tuple[int, int]] = {}
    for rk in range(32):
        lf = DIAG_BASE / f"ENS_STATE_201803/logs/lislog_ENS_STATE_201803.{rk:04d}"
        with lf.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "local domain   " in line:
                    p = line.split()
                    minlat, minlon = float(p[3]), float(p[5])
                    r0 = int(round((minlat - 30.0) / 0.05))
                    c0 = int(round((minlon - (-10.0)) / 0.05))
                    rank_origins[rk] = (c0, r0)
                    break

    runs = [
        "ENS_STATE_201803",
        "ENS_STATE_201803_noRyu",
        "ENS_FORC_201803",
        "ENS_FORC_201803_noRyu",
        "DA_nocdf_201803_diag",
        "DA_cdf_201803_diag",
        "DA_corr_201803_diag",
    ]

    csv_rows: list[dict[str, Any]] = []
    json_detail: dict[str, Any] = {}
    n_workers = min(6, os.cpu_count() or 2)

    for run_id in runs:
        fpaths = sorted(glob.glob(str(DIAG_BASE / run_id / "output" / "mech_diag.*.txt")))
        print(f"  [D2] Parsing {run_id} ({len(fpaths)} proc files) with {n_workers} workers...")
        tasks = []
        for fp in fpaths:
            rk = int(os.path.basename(fp).split(".")[1])
            c0, r0 = rank_origins[rk]
            tasks.append((fp, c0, r0, cell_id_2d))
        with mp.Pool(n_workers) as pool:
            parts = pool.map(_parse_single_mech_file, tasks)

        pert = np.concatenate([p["pert"] for p in parts], axis=0)
        qc = np.concatenate([p["qc"] for p in parts], axis=0)
        setp = np.concatenate([p["setp"] for p in parts], axis=0)
        setd = np.concatenate([p["setd"] for p in parts], axis=0)

        print(f"       records: PERT={len(pert)}, QCSM={len(qc)}, SETM/SETP={len(setp)}, SETD={len(setd)}")

        # Build operation vectors: (name, gid_arr, L1, L2, L3, L4, Tot)
        ops = []
        if len(pert) > 0:
            g = pert[:, 0].astype(np.int32)
            ops.append(("w_pert_state", g, pert[:, 1], pert[:, 2], pert[:, 3], pert[:, 4], np.sum(pert[:, 1:5], axis=1)))
            ops.append(("w_ryu_state", g, pert[:, 5], pert[:, 6], pert[:, 7], pert[:, 8], np.sum(pert[:, 5:9], axis=1)))
        if len(qc) > 0:
            g = qc[:, 0].astype(np.int32)
            z = np.zeros_like(qc[:, 1])
            ops.append(("w_qc_bounds", g, qc[:, 1], z, z, z, qc[:, 1]))
        if len(setp) > 0:
            g = setp[:, 0].astype(np.int32)
            ops.append(("w_midrange_pert", g, setp[:, 1], setp[:, 2], setp[:, 3], setp[:, 4], np.sum(setp[:, 1:5], axis=1)))
            ops.append(("w_recenter_setp", g, setp[:, 5], setp[:, 6], setp[:, 7], setp[:, 8], np.sum(setp[:, 5:9], axis=1)))
        if len(setd) > 0:
            g = setd[:, 0].astype(np.int32)
            ops.append(("w_midrange_da", g, setd[:, 1], setd[:, 2], setd[:, 3], setd[:, 4], np.sum(setd[:, 1:5], axis=1)))
            ops.append(("w_enkf_incr_applied", g, setd[:, 5], setd[:, 6], setd[:, 7], setd[:, 8], np.sum(setd[:, 5:9], axis=1)))

        run_summary: dict[str, Any] = {"counts": {"PERT": len(pert), "QCSM": len(qc), "SETP_SETM": len(setp), "SETD": len(setd)}}

        # 1. Domain-wide by layer (L1..L4, Total)
        for op_name, g, l1, l2, l3, l4, tot in ops:
            for lay_lbl, vec in [("L1", l1), ("L2", l2), ("L3", l3), ("L4", l4), ("Total", tot)]:
                st = _summarize_1d(vec, N_CELLS)
                csv_rows.append({
                    "section": "D2_state_mech_diag",
                    "run_id": run_id,
                    "month": "2018-03",
                    "operation": op_name,
                    "stratum_type": "layer",
                    "stratum": lay_lbl,
                    "n_cells": N_CELLS,
                    **st,
                })
                if lay_lbl == "Total":
                    run_summary[op_name] = st

        # 2. Stratified by soil texture (Total 4-layer sum) — for key runs (ENS_STATE, ENS_STATE_noRyu, ENS_FORC, DA_nocdf_diag, DA_cdf_diag)
        if run_id in ("ENS_STATE_201803", "ENS_STATE_201803_noRyu", "ENS_FORC_201803", "DA_nocdf_201803_diag", "DA_cdf_201803_diag"):
            for tid, tname in TEXTURE_NAMES.items():
                nc_tex = int(np.sum(tex_by_cid == tid))
                for op_name, g, l1, l2, l3, l4, tot in ops:
                    mask = (tex_by_cid[g] == tid)
                    st = _summarize_1d(tot[mask], nc_tex)
                    csv_rows.append({
                        "section": "D2_state_mech_diag",
                        "run_id": run_id,
                        "month": "2018-03",
                        "operation": op_name,
                        "stratum_type": "texture",
                        "stratum": tname,
                        "n_cells": nc_tex,
                        **st,
                    })

            # 3. Stratified by initial theta1 class (Total 4-layer sum)
            for cid, clbl in enumerate(THETA1_LABELS):
                nc_cls = int(np.sum(smc_cls_by_cid == cid))
                for op_name, g, l1, l2, l3, l4, tot in ops:
                    mask = (smc_cls_by_cid[g] == cid)
                    st = _summarize_1d(tot[mask], nc_cls)
                    csv_rows.append({
                        "section": "D2_state_mech_diag",
                        "run_id": run_id,
                        "month": "2018-03",
                        "operation": op_name,
                        "stratum_type": "theta1_class",
                        "stratum": clbl,
                        "n_cells": nc_cls,
                        **st,
                    })

        json_detail[run_id] = run_summary

    return csv_rows, json_detail


# ---------------------------------------------------------------------------
# D3: Standalone offline GMAO replay on 35 cells (5 per texture), Mar & Jul 2018
# ---------------------------------------------------------------------------
def read_dapert_for_replay(path: Path) -> dict[str, np.ndarray]:
    stride = REC_BYTES + 8
    raw = np.fromfile(path, dtype=np.uint8)
    n_rec = raw.size // stride
    assert n_rec == 112 and raw.size == n_rec * stride
    view = raw.reshape(n_rec, stride)[:, 4:-4]
    def f32(s, c):
        return np.frombuffer(view[s:s+c].tobytes(), dtype=">f4").reshape(c, N_CELLS, N_ENS)
    def i32(s, c):
        return np.frombuffer(view[s:s+c].tobytes(), dtype=">i4").reshape(c, N_CELLS, N_ENS)
    return {
        "forc_ntrmdt": f32(0, 2),
        "forc_rseed": i32(2, 35),
        "state_ntrmdt": f32(37, 4),
        "state_rseed": i32(41, 35),
    }


def select_35_cells() -> list[dict[str, Any]]:
    """Select 35 interior land cells (5 per texture across all 7 NorthMor textures) with exact MPI stencil."""
    with nc.Dataset(LIS_INPUT) as ds:
        tex_2d = np.argmax(np.asarray(ds["TEXTURE"][:]), axis=0) + 1
    rst_p = NM / "smap_assimilation_2016_2020/OPL_noirr_2016_2020/restarts/LIS_RST_NOAHMP401_201801010000.d01.nc"
    with nc.Dataset(rst_p) as ds:
        lat_t = np.asarray(ds["lat"][:], dtype=np.float64)
        lon_t = np.asarray(ds["lon"][:], dtype=np.float64)
    r_t = np.rint((lat_t - 30.0) / 0.05).astype(int)
    c_t = np.rint((lon_t - (-10.0)) / 0.05).astype(int)
    cell_id_2d = np.full((121, 181), -1, dtype=int)
    cell_id_2d[r_t, c_t] = np.arange(N_CELLS)

    # Exact 4x8 MPI decomposition (46,45,45,45) x (16,15,...,15)
    x_splits = [0, 46, 91, 136, 181]
    y_splits = [0, 16, 31, 46, 61, 76, 91, 106, 121]
    stencil_info: dict[int, dict[str, Any]] = {}
    for px in range(4):
        for py in range(8):
            c0, c1 = x_splits[px], x_splits[px + 1]
            r0, r1 = y_splits[py], y_splits[py + 1]
            lnc, lnr = c1 - c0, r1 - r0
            gauss_stored = False
            prev_cid = -1
            for i in range(lnc):
                for j in range(lnr):
                    cid = int(cell_id_2d[r0 + j, c0 + i])
                    if not gauss_stored:
                        if cid >= 0:
                            stencil_info[cid] = {
                                "px": px, "py": py, "parity": "odd",
                                "ny_stencil": 1, "target_pos": 1, "stencil_cids": [cid],
                            }
                        prev_cid = cid
                        gauss_stored = True
                    else:
                        if cid >= 0:
                            stencil_info[cid] = {
                                "px": px, "py": py, "parity": "even",
                                "ny_stencil": 2, "target_pos": 2, "stencil_cids": [prev_cid, cid],
                            }
                        gauss_stored = False

    selected = []
    for tid, tname in TEXTURE_NAMES.items():
        # Eligible interior land cells (if even parity, require land predecessor so its rseed is archived in DAPERT)
        cands = [
            cid for cid in range(N_CELLS)
            if int(tex_2d[r_t[cid], c_t[cid]]) == tid
            and cid in stencil_info
            and all(sc >= 0 for sc in stencil_info[cid]["stencil_cids"])
        ]
        # Deterministic evenly spaced pick of 5 cells across the texture
        idx_pick = np.linspace(0, len(cands) - 1, 5, dtype=int)
        for k, ip in enumerate(idx_pick):
            cid = cands[int(ip)]
            si = stencil_info[cid]
            selected.append({
                "idx_35": len(selected),
                "cell_idx": cid,
                "row": int(r_t[cid]),
                "col": int(c_t[cid]),
                "lat": float(lat_t[cid]),
                "lon": float(lon_t[cid]),
                "texture_id": tid,
                "texture": tname,
                **si,
            })
    assert len(selected) == 35
    return selected


def run_fortran_replay_one(
    cells: list[dict[str, Any]],
    init_ntrmdt: np.ndarray,  # (n_pert, N_CELLS, 20)
    init_rseed: np.ndarray,   # (35, N_CELLS, 20)
    n_pert: int,
    n_steps: int,
    ptype_int: int,
    dtstep: float,
    tcorr: float,
    std_vec: list[float],
    ccorr_mat: np.ndarray,
    tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invoke standalone Fortran replay_gmao_driver and return (final_ntrmdt, final_rseed, pert_out)."""
    in_bin = REPLAY_DIR / f"in_{tag}.bin"
    out_bin = REPLAY_DIR / f"out_{tag}.bin"

    n_cells = len(cells)
    with in_bin.open("wb") as fh:
        fh.write(struct.pack(">5i", n_cells, N_ENS, n_pert, n_steps, ptype_int))
        fh.write(struct.pack(">5f", dtstep, tcorr, 2.5, 0.05, 0.05))
        fh.write(np.asarray(std_vec, dtype=">f4").tobytes())
        # Fortran column-major (n_pert, n_pert)
        fh.write(np.asfortranarray(ccorr_mat, dtype=">f4").tobytes(order="F"))
        fh.write(np.asarray([c["ny_stencil"] for c in cells], dtype=">i4").tobytes())
        fh.write(np.asarray([c["target_pos"] for c in cells], dtype=">i4").tobytes())
        for c in cells:
            ny_s = c["ny_stencil"]
            scids = c["stencil_cids"]
            # Fortran shape: ntrmdt_s(n_pert, 1, ny_s, n_ens), rseed_s(35, 1, ny_s, n_ens)
            nt_arr = np.zeros((n_pert, 1, ny_s, N_ENS), dtype=">f4", order="F")
            rs_arr = np.zeros((NRANDSEED, 1, ny_s, N_ENS), dtype=">i4", order="F")
            for j, sc in enumerate(scids):
                nt_arr[:, 0, j, :] = init_ntrmdt[:, sc, :]
                rs_arr[:, 0, j, :] = init_rseed[:, sc, :]
            fh.write(nt_arr.tobytes(order="F"))
            fh.write(rs_arr.tobytes(order="F"))

    subprocess.run([str(REPLAY_BIN), str(in_bin), str(out_bin)], check=True)

    # Read output binary (big-endian Fortran stream, column-major order)
    raw = out_bin.read_bytes()
    off = 0
    sz_nt = n_pert * N_ENS * n_cells * 4
    final_nt = np.frombuffer(raw[off:off + sz_nt], dtype=">f4").reshape((n_pert, N_ENS, n_cells), order="F").copy()
    off += sz_nt
    sz_rs = NRANDSEED * N_ENS * n_cells * 4
    final_rs = np.frombuffer(raw[off:off + sz_rs], dtype=">i4").reshape((NRANDSEED, N_ENS, n_cells), order="F").copy()
    off += sz_rs
    sz_pt = n_pert * N_ENS * n_steps * n_cells * 4
    pert_out = np.frombuffer(raw[off:off + sz_pt], dtype=">f4").reshape((n_pert, N_ENS, n_steps, n_cells), order="F").copy()
    off += sz_pt
    assert off == len(raw), f"Output size mismatch: {off} vs {len(raw)}"
    return final_nt, final_rs, pert_out


def run_d3_validation(cells: list[dict[str, Any]]) -> tuple[bool, dict[str, Any], dict[str, np.ndarray]]:
    print("[D3] Running standalone offline GMAO replay on 35 cells (March & July 2018, forcing & state)...")
    cids = [c["cell_idx"] for c in cells]
    val_report: dict[str, Any] = {}
    replayed_perts: dict[str, np.ndarray] = {}
    all_valid = True

    months = [
        ("2018-03", "201803010000", "201804010000", 31),
        ("2018-07", "201807010000", "201808010000", 31),
    ]
    for mlbl, ts_start, ts_end, ndays in months:
        p_start = NM / f"smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/restarts/pert/LIS_DAPERT_{ts_start}.d01.bin"
        p_end = NM / f"smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/restarts/pert/LIS_DAPERT_{ts_end}.d01.bin"
        d_start = read_dapert_for_replay(p_start)
        d_end = read_dapert_for_replay(p_end)

        # Forcing: 1hr -> 24*ndays = 744 steps, dtstep=900, tcorr=86400, std=[0.30, 0.50], ccorr=-0.8
        cc_forc = np.array([[1.0, -0.8], [-0.8, 1.0]], dtype=np.float32)
        f_nt, f_rs, f_pert = run_fortran_replay_one(
            cells, d_start["forc_ntrmdt"], d_start["forc_rseed"],
            n_pert=2, n_steps=24 * ndays, ptype_int=1,
            dtstep=900.0, tcorr=86400.0, std_vec=[0.30, 0.50], ccorr_mat=cc_forc,
            tag=f"forc_{mlbl}",
        )
        # Archived end-of-month for the 35 cells: (2, 20, 35)
        ref_f_nt = np.transpose(d_end["forc_ntrmdt"][:, cids, :], (0, 2, 1))
        ref_f_rs = np.transpose(d_end["forc_rseed"][:, cids, :], (0, 2, 1))
        f_rs_exact = int(np.sum(f_rs == ref_f_rs))
        f_rs_tot = int(ref_f_rs.size)
        f_nt_exact = int(np.sum(f_nt == ref_f_nt))
        f_nt_tot = int(ref_f_nt.size)
        f_nt_max = float(np.max(np.abs(f_nt.astype(np.float64) - ref_f_nt.astype(np.float64))))

        # State: 3hr -> 8*ndays = 248 steps, dtstep=900, tcorr=43200, std=[0.004, 0, 0, 0], ccorr=I4
        cc_state = np.eye(4, dtype=np.float32)
        s_nt, s_rs, s_pert = run_fortran_replay_one(
            cells, d_start["state_ntrmdt"], d_start["state_rseed"],
            n_pert=4, n_steps=8 * ndays, ptype_int=0,
            dtstep=900.0, tcorr=43200.0, std_vec=[0.004, 0.0, 0.0, 0.0], ccorr_mat=cc_state,
            tag=f"state_{mlbl}",
        )
        ref_s_nt = np.transpose(d_end["state_ntrmdt"][:, cids, :], (0, 2, 1))
        ref_s_rs = np.transpose(d_end["state_rseed"][:, cids, :], (0, 2, 1))
        s_rs_exact = int(np.sum(s_rs == ref_s_rs))
        s_rs_tot = int(ref_s_rs.size)
        s_nt_exact = int(np.sum(s_nt == ref_s_nt))
        s_nt_tot = int(ref_s_nt.size)
        s_nt_max = float(np.max(np.abs(s_nt.astype(np.float64) - ref_s_nt.astype(np.float64))))

        ok_m = (f_rs_exact == f_rs_tot) and (s_rs_exact == s_rs_tot) and (f_nt_max == 0.0) and (s_nt_max == 0.0)
        if not ok_m:
            all_valid = False
        val_report[mlbl] = {
            "validated_bit_exact": ok_m,
            "forcing_rseed_exact": f"{f_rs_exact}/{f_rs_tot}",
            "forcing_ntrmdt_bit_exact": f"{f_nt_exact}/{f_nt_tot}",
            "forcing_ntrmdt_max_abs_diff": f_nt_max,
            "state_rseed_exact": f"{s_rs_exact}/{s_rs_tot}",
            "state_ntrmdt_bit_exact": f"{s_nt_exact}/{s_nt_tot}",
            "state_ntrmdt_max_abs_diff": s_nt_max,
        }
        print(
            f"  [D3] {mlbl}: FORC rseed={f_rs_exact}/{f_rs_tot}, ntrmdt_exact={f_nt_exact}/{f_nt_tot} (max_diff={f_nt_max:.3e}) | "
            f"STATE rseed={s_rs_exact}/{s_rs_tot}, ntrmdt_exact={s_nt_exact}/{s_nt_tot} (max_diff={s_nt_max:.3e}) -> {'PASS' if ok_m else 'FAIL'}"
        )
        replayed_perts[f"forc_{mlbl}"] = f_pert  # (2, 20, 744, 35)
        replayed_perts[f"state_{mlbl}"] = s_pert  # (4, 20, 248, 35)

    return all_valid, val_report, replayed_perts


# ---------------------------------------------------------------------------
# D4: Full forcing perturbation chain + k=1 bug + TotalPrecip_tavg control
# ---------------------------------------------------------------------------
def extract_imerg_halfhourly_bilinear(cells: list[dict[str, Any]], ym: str, ndays: int) -> np.ndarray:
    """
    Extract exact bilinear-interpolated IMERG V07B half-hourly precipitation (kg/m2/s)
    for the 35 cells across all 48*ndays half-hour slots in YYYYMM.
    Matches LIS bilinear interpolation on IMERG 0.1 deg grid (-179.95..179.95, -89.95..89.95).
    """
    # Precompute bilinear indices & weights for the 35 cells
    lats = np.array([c["lat"] for c in cells], dtype=np.float64)
    lons = np.array([c["lon"] for c in cells], dtype=np.float64)
    fx = (lons - (-179.95)) / 0.1
    fy = (lats - (-89.95)) / 0.1
    i0 = np.floor(fx).astype(int)
    j0 = np.floor(fy).astype(int)
    wx = fx - i0
    wy = fy - j0

    # Bounding box in IMERG array to read minimal slice
    imin, imax = int(i0.min()), int(i0.max()) + 2
    jmin, jmax = int(j0.min()), int(j0.max()) + 2
    li0 = i0 - imin
    lj0 = j0 - jmin

    # Map YYYYMMDD-HHMM -> half-hour index 0..(48*ndays-1)
    files = sorted(glob.glob(str(IMERG_DIR / ym / f"3B-HHR.MS.MRG.3IMERG.{ym}*.HDF5")))
    rain_hh = np.zeros((ndays * 48, len(cells)), dtype=np.float64)
    for fp in files:
        bn = os.path.basename(fp)
        # 3B-HHR.MS.MRG.3IMERG.20180301-S000000-E002959.0000.V07B.HDF5
        ymd = bn.split(".")[4].split("-")[0]
        hhmm = bn.split("-S")[1][:4]
        day = int(ymd[6:8])
        hr = int(hhmm[:2])
        mn = int(hhmm[2:4])
        slot = (day - 1) * 48 + hr * 2 + (1 if mn >= 30 else 0)
        if 0 <= slot < ndays * 48:
            with h5py.File(fp, "r") as hf:
                sub = np.asarray(hf["Grid/precipitation"][0, imin:imax, jmin:jmax], dtype=np.float64)
            # Replace fill values (<0) with 0
            sub = np.where(sub < 0.0, 0.0, sub)
            v00 = sub[li0, lj0]
            v10 = sub[li0 + 1, lj0]
            v01 = sub[li0, lj0 + 1]
            v11 = sub[li0 + 1, lj0 + 1]
            val_mmhr = (
                (1 - wx) * (1 - wy) * v00
                + wx * (1 - wy) * v10
                + (1 - wx) * wy * v01
                + wx * wy * v11
            )
            rain_hh[slot, :] = val_mmhr / 3600.0  # kg/m2/s
    return rain_hh


def run_d4_forcing_chain(
    cells: list[dict[str, Any]],
    replayed_perts: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("[D4] Reproducing full LIS_metforcingMod.F90 forcing chain and verifying TotalPrecip_tavg...")
    rows_csv: list[dict[str, Any]] = []
    d4_report: dict[str, Any] = {}

    rows_35 = np.array([c["row"] for c in cells], dtype=int)
    cols_35 = np.array([c["col"] for c in cells], dtype=int)

    months = [
        ("2018-03", "201803", "201804", 31),
        ("2018-07", "201807", "201808", 31),
    ]

    for mlbl, ym, ym_next, ndays in months:
        f_pert = replayed_perts[f"forc_{mlbl}"]  # (2, 20, 744, 35) float32: var 0=SWdown, var 1=Rainf
        # Notice step index istep = 0..743 corresponds to LIS timestamps:
        #   istep=0 -> day 1 01:00, ..., istep=23 -> day 2 00:00, ..., istep=743 -> next month day 1 00:00!
        # Let's extract half-hourly IMERG for the month AND day 1 00:00 of next month (for step 743 at 00:00!)
        rain_hh = extract_imerg_halfhourly_bilinear(cells, ym, ndays)  # (48*ndays, 35)
        # Also get 00:00-00:29 of next month day 1 for the very last step (day_next 00:00)
        next_f = sorted(glob.glob(str(IMERG_DIR / ym_next / f"3B-HHR.MS.MRG.3IMERG.{ym_next}01-S000000*.HDF5")))
        if next_f:
            rain_next0 = extract_imerg_halfhourly_bilinear(cells, ym_next, 1)[0:1, :]
        else:
            rain_next0 = np.zeros((1, len(cells)), dtype=np.float64)

        # Build exact 96*ndays 15-min unperturbed rainfall series (steps 00:15 .. next_day 00:00 for each day!)
        # For day d (0..ndays-1), LIS daily file LIS_HIST_{day+1}0000 averages the 96 steps:
        #   00:15 (slot 2*h=0), 00:30 (slot 1), 00:45 (slot 1), 01:00 (slot 2), ..., 23:45 (slot 47), 24:00=next 00:00 (slot 48)
        # In get_imerg.F90: mn in [0,30) -> section 1 (hh:00-29), mn in [30,60) -> section 2 (hh:30-59)
        rain_hh_ext = np.vstack([rain_hh, rain_next0])  # (48*ndays + 1, 35)
        n_15m = ndays * 96
        rain_15m_unpert = np.zeros((n_15m, len(cells)), dtype=np.float64)
        for s in range(n_15m):
            # Step s has timestamp (s+1)*15 min after month start 00:00
            tot_min = (s + 1) * 15
            slot_hh = tot_min // 30
            rain_15m_unpert[s, :] = rain_hh_ext[slot_hh, :]

        # Read archived LIS daily TotalPrecip_tavg from OPL, DA_nocdf, and ENS_corr for those 35 cells
        def read_lis_daily_35(run_dir: Path, is_monthly: bool) -> np.ndarray:
            out = np.zeros((ndays, len(cells)), dtype=np.float64)
            # Daily files for month YYYY-MM are LIS_HIST_YYYYMM020000 .. LIS_HIST_YYYY(MM+1)010000
            for d in range(ndays):
                if d + 2 <= ndays:
                    ymd_f = f"{ym}{d+2:02d}"
                    sub_ym = ym
                else:
                    ymd_f = f"{ym_next}01"
                    sub_ym = ym_next
                if is_monthly:
                    fp = run_dir / f"output/{mlbl}/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd_f}0000.d01.nc"
                else:
                    fp = run_dir / f"output/SURFACEMODEL/{sub_ym}/LIS_HIST_{ymd_f}0000.d01.nc"
                with nc.Dataset(fp) as ds:
                    arr = np.asarray(ds["TotalPrecip_tavg"][:], dtype=np.float64)
                out[d, :] = arr[rows_35, cols_35] * 86400.0  # mm/day
            return out

        opl_daily = read_lis_daily_35(NM / "smap_assimilation_2016_2020/OPL_noirr_2016_2020", True)
        da_daily = read_lis_daily_35(NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", True)
        ens_corr_daily = read_lis_daily_35(NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_corr_2018", False)

        # Verify unperturbed IMERG 15-min daily mean against OPL TotalPrecip_tavg!
        imerg_daily = rain_15m_unpert.reshape(ndays, 96, len(cells)).mean(axis=1) * 86400.0
        opl_check_max = float(np.max(np.abs(imerg_daily - opl_daily)))
        opl_check_mae = float(np.mean(np.abs(imerg_daily - opl_daily)))
        print(f"  [D4-check] {mlbl} IMERG bilinear vs OPL TotalPrecip_tavg: max_abs={opl_check_max:.6f} mm/d, MAE={opl_check_mae:.6f} mm/d")

        # Now apply exact LIS_metforcingMod.F90:1426-1474 at every :00 step (steps s = 3, 7, 11, ..., 96*ndays-1 -> index istep = 0..743)!
        # Three modes:
        #   1. prod_buggy_k1 (pert_bias_corr=1, k=1 bug at line 1458)
        #   2. fixed_kf      (pert_bias_corr=1, fixed k=f)
        #   3. no_ryu        (pert_bias_corr=0, as in ENS_corr / DA_corr)
        rain_at_hr = rain_15m_unpert[3::4, :].astype(np.float32)  # (744, 35)
        pert_rain = np.transpose(f_pert[1, :, :, :], (1, 2, 0)).astype(np.float32)  # (744, 35, 20)
        pert_sw = np.transpose(f_pert[0, :, :, :], (1, 2, 0)).astype(np.float32)    # (744, 35, 20)

        def apply_forcing_chain(base_hr: np.ndarray, mult: np.ndarray, mode: str, vmin: float, vmax: float) -> tuple[np.ndarray, np.ndarray]:
            """Replicate LIS_metforcingMod.F90:1426-1474 in exact float32 arithmetic."""
            # base_hr: (744, 35), mult: (744, 35, 20)
            fv = np.repeat(base_hr[:, :, None], N_ENS, axis=2).astype(np.float32)
            if mode in ("prod_buggy_k1", "fixed_kf"):
                # Lines 1439-1443: only m=1..19 multiplied; m=20 (index 19) untouched!
                fv[:, :, :19] = fv[:, :, :19] * mult[:, :, :19]
                # Recentering (lines 1450-1469): nxx = 10, f = 1 (0..9, unpert=9), f = 2 (10..19, unpert=19)
                # Group 1 (f=1): t_unpert = m10 (index 9), m = 0..8
                delta1 = np.sum(fv[:, :, 0:9] - fv[:, :, 9:10], axis=2, keepdims=True, dtype=np.float32) / np.float32(9.0)
                fv_g1_new = fv[:, :, 0:9] - delta1
                # Group 2 (f=2): t_unpert = m20 (index 19)
                if mode == "prod_buggy_k1":
                    # BUGGY: sums over k=1 (indices 0..8, BEFORE or AFTER update? AFTER! Because loop f=1 runs FIRST!)
                    delta2 = np.sum(fv_g1_new - fv[:, :, 19:20], axis=2, keepdims=True, dtype=np.float32) / np.float32(9.0)
                else:
                    delta2 = np.sum(fv[:, :, 10:19] - fv[:, :, 19:20], axis=2, keepdims=True, dtype=np.float32) / np.float32(9.0)
                fv[:, :, 0:9] = fv_g1_new
                fv[:, :, 10:19] = fv[:, :, 10:19] - delta2
            else:
                # pert_bias_corr == 0: ALL 20 members multiplied, no recentering
                fv = fv * mult
            clamped_low = (fv < np.float32(vmin))
            fv = np.clip(fv, np.float32(vmin), np.float32(vmax))
            return fv, clamped_low

        rain_prod, cl_prod = apply_forcing_chain(rain_at_hr, pert_rain, "prod_buggy_k1", 0.0, 1.0)
        rain_fixed, cl_fixed = apply_forcing_chain(rain_at_hr, pert_rain, "fixed_kf", 0.0, 1.0)
        rain_noryu, cl_noryu = apply_forcing_chain(rain_at_hr, pert_rain, "no_ryu", 0.0, 1.0)

        # Also evaluate unit-forcing effective multipliers for SWdown (base = 1.0, bounds [0, 1600]) and Rainf (base = 1.0, bounds [0, 1e6])
        unit_base = np.ones_like(rain_at_hr, dtype=np.float32)
        sw_eff_prod, _ = apply_forcing_chain(unit_base, pert_sw, "prod_buggy_k1", 0.0, 1600.0)
        sw_eff_fixed, _ = apply_forcing_chain(unit_base, pert_sw, "fixed_kf", 0.0, 1600.0)
        sw_eff_noryu, _ = apply_forcing_chain(unit_base, pert_sw, "no_ryu", 0.0, 1600.0)

        rain_eff_prod, _ = apply_forcing_chain(unit_base, pert_rain, "prod_buggy_k1", 0.0, 100.0)
        rain_eff_fixed, _ = apply_forcing_chain(unit_base, pert_rain, "fixed_kf", 0.0, 100.0)
        rain_eff_noryu, _ = apply_forcing_chain(unit_base, pert_rain, "no_ryu", 0.0, 100.0)

        # Reconstruct full 15-min daily ensemble-mean rainfall (25% perturbed :00 + 75% unperturbed :15,:30,:45)
        def daily_ens_mean_mm(hr_pert_20: np.ndarray) -> np.ndarray:
            full = np.repeat(rain_15m_unpert[:, :, None], N_ENS, axis=2)
            full[3::4, :, :] = hr_pert_20.astype(np.float64)
            return full.mean(axis=2).reshape(ndays, 96, len(cells)).mean(axis=1) * 86400.0

        sim_da_daily = daily_ens_mean_mm(rain_prod)
        sim_fixed_daily = daily_ens_mean_mm(rain_fixed)
        sim_noryu_daily = daily_ens_mean_mm(rain_noryu)

        # Control check against LIS archived TotalPrecip_tavg!
        err_da_max = float(np.max(np.abs(sim_da_daily - da_daily)))
        err_da_mae = float(np.mean(np.abs(sim_da_daily - da_daily)))
        err_corr_max = float(np.max(np.abs(sim_noryu_daily - ens_corr_daily)))
        err_corr_mae = float(np.mean(np.abs(sim_noryu_daily - ens_corr_daily)))
        err_da_vs_fixed_max = float(np.max(np.abs(sim_fixed_daily - da_daily)))

        # Monthly totals (mm) averaged over the 35 cells
        tot_opl_mm = float(np.mean(np.sum(opl_daily, axis=0)))
        tot_da_lis_mm = float(np.mean(np.sum(da_daily, axis=0)))
        tot_da_sim_mm = float(np.mean(np.sum(sim_da_daily, axis=0)))
        tot_fixed_sim_mm = float(np.mean(np.sum(sim_fixed_daily, axis=0)))
        tot_noryu_sim_mm = float(np.mean(np.sum(sim_noryu_daily, axis=0)))
        tot_corr_lis_mm = float(np.mean(np.sum(ens_corr_daily, axis=0)))

        print(
            f"  [D4-CTRL] {mlbl} TotalPrecip_tavg (35 cells):\n"
            f"     OPL LIS={tot_opl_mm:.4f} mm | DA_nocdf LIS={tot_da_lis_mm:.4f} vs SIM(k=1)={tot_da_sim_mm:.4f} (MAE={err_da_mae:.6f}, max={err_da_max:.6f} mm/d)\n"
            f"     SIM(k=f fixed)={tot_fixed_sim_mm:.4f} mm (vs DA_nocdf LIS max={err_da_vs_fixed_max:.6f} mm/d) -> k=1 bug effect = {tot_da_sim_mm - tot_fixed_sim_mm:+.4f} mm\n"
            f"     ENS_corr LIS={tot_corr_lis_mm:.4f} vs SIM(noRyu)={tot_noryu_sim_mm:.4f} (MAE={err_corr_mae:.6f}, max={err_corr_max:.6f} mm/d)"
        )

        # Per-member (1..20) and Group (1-10, 11-20, 1-20) rainfall & multiplier stats
        # Monthly rainfall per member (including 75% unperturbed 15-min steps AND at :00 perturbed hours only)
        wet_mask = rain_at_hr > 0.0  # (744, 35)
        rain_unpert_hr_sum = float(np.mean(np.sum(rain_at_hr * 900.0, axis=0)))  # mm contributed by :00 steps
        rain_unpert_full_sum = float(np.mean(np.sum(rain_15m_unpert * 900.0, axis=0)))  # mm over all 96*ndays steps

        def member_stats_block(mode_lbl: str, rain_hr_20: np.ndarray, cl_low: np.ndarray, rain_eff: np.ndarray, sw_eff: np.ndarray) -> dict[str, Any]:
            # Full monthly rain per member (mm) averaged across 35 cells
            full_m = np.repeat(rain_15m_unpert[:, :, None], N_ENS, axis=2)
            full_m[3::4, :, :] = rain_hr_20.astype(np.float64)
            mm_full_m = np.mean(np.sum(full_m * 900.0, axis=0), axis=0)  # (20,)
            mm_hr_m = np.mean(np.sum(rain_hr_20.astype(np.float64) * 900.0, axis=0), axis=0)  # (20,)
            gen_rain_mult_m = np.mean(pert_rain, axis=(0, 1), dtype=np.float64)
            app_rain_mult_m = np.mean(rain_eff, axis=(0, 1), dtype=np.float64)
            gen_sw_mult_m = np.mean(pert_sw, axis=(0, 1), dtype=np.float64)
            app_sw_mult_m = np.mean(sw_eff, axis=(0, 1), dtype=np.float64)
            clamp_pct_m = np.array([
                100.0 * float(np.sum(cl_low[:, :, m] & wet_mask)) / max(1, int(np.sum(wet_mask)))
                for m in range(N_ENS)
            ])

            for m in range(N_ENS):
                rows_csv.append({
                    "section": f"D4_forcing_{mode_lbl}",
                    "run_id": f"replay_35cells_{mode_lbl}",
                    "month": mlbl,
                    "operation": "forcing_rain_and_sw",
                    "stratum_type": "member",
                    "stratum": f"m{m+1:02d}",
                    "n_cells": 35,
                    "n_records": int(744 * 35),
                    "mean_3h_mm": float(gen_rain_mult_m[m]),         # generated Rainf multiplier
                    "std_3h_mm": float(app_rain_mult_m[m]),          # applied effective Rainf multiplier
                    "p05_3h_mm": float(gen_sw_mult_m[m]),            # generated SWdown multiplier
                    "p25_3h_mm": float(app_sw_mult_m[m]),            # applied effective SWdown multiplier
                    "p50_3h_mm": float(mm_hr_m[m]),                  # :00-step rainfall (mm)
                    "p75_3h_mm": float(mm_full_m[m]),                # full monthly rainfall (mm)
                    "p95_3h_mm": float(mm_full_m[m] - rain_unpert_full_sum),  # bias vs unperturbed (mm)
                    "min_3h_mm": float(100.0 * (mm_full_m[m] - rain_unpert_full_sum) / max(rain_unpert_full_sum, 1e-9)),  # bias %
                    "max_3h_mm": float(100.0 * (mm_hr_m[m] - rain_unpert_hr_sum) / max(rain_unpert_hr_sum, 1e-9)),          # :00-step bias %
                    "monthly_sum_mm": float(mm_full_m[m] - rain_unpert_full_sum),
                    "frac_nonzero_pct": float(clamp_pct_m[m]),       # % of wet :00 steps clamped to 0
                })

            grp_out = {}
            for glbl, sl in [("group_1_10", slice(0, 10)), ("group_11_20", slice(10, 20)), ("all_1_20", slice(0, 20))]:
                g_full = float(np.mean(mm_full_m[sl]))
                g_hr = float(np.mean(mm_hr_m[sl]))
                g_gen_r = float(np.mean(gen_rain_mult_m[sl]))
                g_app_r = float(np.mean(app_rain_mult_m[sl]))
                g_gen_s = float(np.mean(gen_sw_mult_m[sl]))
                g_app_s = float(np.mean(app_sw_mult_m[sl]))
                g_cl = float(np.mean(clamp_pct_m[sl]))
                rows_csv.append({
                    "section": f"D4_forcing_{mode_lbl}",
                    "run_id": f"replay_35cells_{mode_lbl}",
                    "month": mlbl,
                    "operation": "forcing_rain_and_sw",
                    "stratum_type": "member_group",
                    "stratum": glbl,
                    "n_cells": 35,
                    "n_records": int(744 * 35),
                    "mean_3h_mm": g_gen_r,
                    "std_3h_mm": g_app_r,
                    "p05_3h_mm": g_gen_s,
                    "p25_3h_mm": g_app_s,
                    "p50_3h_mm": g_hr,
                    "p75_3h_mm": g_full,
                    "p95_3h_mm": g_full - rain_unpert_full_sum,
                    "min_3h_mm": 100.0 * (g_full - rain_unpert_full_sum) / max(rain_unpert_full_sum, 1e-9),
                    "max_3h_mm": 100.0 * (g_hr - rain_unpert_hr_sum) / max(rain_unpert_hr_sum, 1e-9),
                    "monthly_sum_mm": g_full - rain_unpert_full_sum,
                    "frac_nonzero_pct": g_cl,
                })
                grp_out[glbl] = {
                    "gen_rain_mult": g_gen_r, "app_rain_mult": g_app_r,
                    "gen_sw_mult": g_gen_s, "app_sw_mult": g_app_s,
                    "full_rain_mm": g_full, "bias_full_mm": g_full - rain_unpert_full_sum,
                    "bias_full_pct": 100.0 * (g_full - rain_unpert_full_sum) / max(rain_unpert_full_sum, 1e-9),
                    "hr_rain_mm": g_hr, "bias_hr_pct": 100.0 * (g_hr - rain_unpert_hr_sum) / max(rain_unpert_hr_sum, 1e-9),
                    "wet_clamped_zero_pct": g_cl,
                }
            return grp_out

        g_prod = member_stats_block("prod_buggy_k1", rain_prod, cl_prod, rain_eff_prod, sw_eff_prod)
        g_fixed = member_stats_block("fixed_kf", rain_fixed, cl_fixed, rain_eff_fixed, sw_eff_fixed)
        g_noryu = member_stats_block("no_ryu", rain_noryu, cl_noryu, rain_eff_noryu, sw_eff_noryu)

        d4_report[mlbl] = {
            "imerg_vs_opl_max_mmday": opl_check_max,
            "imerg_vs_opl_mae_mmday": opl_check_mae,
            "sim_prod_vs_da_lis_max_mmday": err_da_max,
            "sim_prod_vs_da_lis_mae_mmday": err_da_mae,
            "sim_fixed_vs_da_lis_max_mmday": err_da_vs_fixed_max,
            "sim_noryu_vs_ens_corr_lis_max_mmday": err_corr_max,
            "sim_noryu_vs_ens_corr_lis_mae_mmday": err_corr_mae,
            "monthly_totals_35cells_mm": {
                "OPL_LIS": tot_opl_mm,
                "DA_nocdf_LIS": tot_da_lis_mm,
                "SIM_prod_buggy_k1": tot_da_sim_mm,
                "SIM_fixed_kf": tot_fixed_sim_mm,
                "SIM_no_ryu": tot_noryu_sim_mm,
                "ENS_corr_LIS": tot_corr_lis_mm,
                "k1_bug_effect_mm": tot_da_sim_mm - tot_fixed_sim_mm,
                "k1_bug_effect_pct": 100.0 * (tot_da_sim_mm - tot_fixed_sim_mm) / max(tot_opl_mm, 1e-9),
            },
            "groups_prod_buggy_k1": g_prod,
            "groups_fixed_kf": g_fixed,
            "groups_no_ryu": g_noryu,
        }

    return rows_csv, d4_report


def main() -> None:
    d2_rows, d2_detail = run_d2_mech_diag()

    cells_35 = select_35_cells()
    d3_ok, d3_report, replayed = run_d3_validation(cells_35)

    d4_rows: list[dict[str, Any]] = []
    d4_report: dict[str, Any] = {}
    if d3_ok:
        d4_rows, d4_report = run_d4_forcing_chain(cells_35, replayed)
    else:
        print("[D3 FAILED] Stopping D4 as required by validation gate!")

    df_all = pd.DataFrame(d2_rows + d4_rows)
    out_csv = STEP1_DIR / "applied_vs_generated_perturbations.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"  -> Wrote {out_csv} ({len(df_all)} rows)")

    cache_path = CACHE_DIR / "step1_partD_audit.json"
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "D2_mech_diag_summary": d2_detail,
                "D3_selected_35_cells": cells_35,
                "D3_offline_replay_validation": d3_report,
                "D3_all_validated": d3_ok,
                "D4_forcing_chain_and_k1_bug": d4_report,
            },
            fh,
            indent=2,
        )
    print(f"  -> Wrote {cache_path}")


if __name__ == "__main__":
    main()
