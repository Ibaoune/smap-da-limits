#!/usr/bin/env python3
"""
Audit initial surface and perturbation states per ensemble member and spin-ups (Step 1 - Part B).

Description:
    Verifies the exact surface and perturbation restart files actually read by LIS
    according to archived and active lislog files (B1); performs member-by-member
    comparisons across all 2016-2020, 2017, 2018, and March 2018 runs across all key
    Noah-MP state variables (B2); builds the run x member (1..20) storage table plus
    ensemble statistics (B3); forensically determines the exact provenance of OL_DAIC_2017
    and OL_DAIC_2018 restarts including spatial characterization of 2018 local discrepancies
    (B4); and characterizes SPINUP_DA, ENS_OPL_2015, and SPINUP_OPL initial dispersion on
    2016-01-01 (B5).
Inputs:
    configs/paths.yaml -> NOAHMP_ROOT (read-only): experiments/NorthMor/, data/lis_input/.
Outputs:
    manuscript/data/step1/initial_states_by_member.csv
    manuscript/data/step1/initial_state_differences.csv
    results/caches/step1_partB_audit.json
Usage:
    python scripts/50_audit_initial_states.py
Dependencies:
    numpy, pandas, netCDF4; Python standard library; internal module smap_da_limits.paths.
Author: M. El Aabaribaoune (@um6p)
Created: 2026-12-19    Last modified: 2026-12-19
"""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import re
import subprocess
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
LIS_INPUT = PATHS.input_key("lis_input")

N_CELLS = 16030
DZ_MM = np.array([100.0, 300.0, 600.0, 1000.0], dtype=np.float64)
TEXTURE_NAMES = {
    1: "Sand", 2: "Loamy Sand", 3: "Sandy Loam", 4: "Silt Loam", 5: "Silt",
    6: "Loam", 7: "Sandy Clay Loam", 8: "Silty Clay Loam", 9: "Clay Loam",
    10: "Sandy Clay", 11: "Silty Clay", 12: "Clay",
}

_SHA_CACHE: dict[str, str] = {}


def sha256_file(path: Path) -> str:
    key = str(path)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA_CACHE[key] = digest
    return digest


def resolve_legacy_path(raw: str) -> Path | None:
    """Resolve legacy directory names (matrix_2016_2020, spinup) to current NOAHMP_ROOT paths."""
    s = raw.strip().strip('"').strip("'")
    if not s or s.lower() == "none":
        return None
    p = Path(s)
    if p.exists():
        return Path(os.path.realpath(p))
    repls = [
        ("/matrix_2016_2020/", "/smap_assimilation_2016_2020/"),
        ("/experiments/NorthMor/SPINUP/", "/experiments/NorthMor/spinup_reference_2005_2015/"),
        ("/experiments/NorthMor/spinup/", "/experiments/NorthMor/spinup_reference_2005_2015/SPINUP_OPL/"),
        ("/experiments/NorthMor/step3_da_2015/", "/experiments/NorthMor/spinup_reference_2005_2015/SPINUP_DA/"),
        ("/experiments/NorthMor/step2_ens_opl_2015/", "/experiments/NorthMor/spinup_reference_2005_2015/ENS_OPL_2015/"),
        ("/experiments/NorthMor/spinup_da/", "/experiments/NorthMor/spinup_reference_2005_2015/SPINUP_DA/"),
        ("/experiments/NorthMor/ens_opl_2015/", "/experiments/NorthMor/spinup_reference_2005_2015/ENS_OPL_2015/"),
    ]
    for old, new in repls:
        if old in s:
            cand = Path(s.replace(old, new))
            if cand.exists():
                return Path(os.path.realpath(cand))
    # Try relative to NOAHMP
    if "experiments/NorthMor/" in s:
        tail = s.split("experiments/NorthMor/", 1)[1]
        for old, new in [
            ("matrix_2016_2020/", "smap_assimilation_2016_2020/"),
            ("spinup/", "spinup_reference_2005_2015/SPINUP_OPL/"),
            ("spinup_da/", "spinup_reference_2005_2015/SPINUP_DA/"),
        ]:
            if tail.startswith(old):
                cand = NM / tail.replace(old, new, 1)
                if cand.exists():
                    return Path(os.path.realpath(cand))
    return None


def read_log_text_for_pattern(run_dir: Path, member_pattern: str | None = None) -> tuple[str, str]:
    """Read lislog text either directly from logs/ or streamed from logs_archive.tar.zst."""
    # First check direct extracted files
    direct_logs = sorted(
        Path(p) for p in glob.glob(str(run_dir / "logs" / "**" / "*lislog*.0000"), recursive=True)
    )
    if member_pattern:
        matched = [p for p in direct_logs if member_pattern in str(p)]
        if matched:
            return str(matched[0].relative_to(NOAHMP)), matched[0].read_text(encoding="utf-8", errors="replace")
    elif direct_logs:
        return str(direct_logs[0].relative_to(NOAHMP)), direct_logs[0].read_text(encoding="utf-8", errors="replace")

    # Otherwise check logs_archive.tar.zst
    arc = run_dir / "logs" / "logs_archive.tar.zst"
    lst = run_dir / "logs" / "logs_archive.list"
    if arc.exists() and lst.exists():
        entries = [line.split("\t", 1)[-1].strip() for line in lst.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        cands = [e for e in entries if "lislog" in e and e.endswith(".0000")]
        if member_pattern:
            cands = [e for e in cands if member_pattern in e]
        if cands:
            chosen = sorted(cands)[0]
            try:
                p1 = subprocess.Popen(
                    ["/srv/software/easybuild/software/Anaconda3/2020.11/bin/zstd", "-dc", str(arc)],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                out = subprocess.check_output(
                    ["tar", "-xOf", "-", chosen],
                    stdin=p1.stdout, text=True, errors="replace",
                )
                p1.wait()
                return f"{arc.relative_to(NOAHMP)}::{chosen}", out
            except (subprocess.CalledProcessError, OSError):
                pass
    return "non vérifiable", ""


def extract_restarts_from_log(log_src: str, text: str) -> dict[str, Any]:
    surf = None
    pert = None
    n_ens_log = None
    for lineno, line in enumerate(text.splitlines(), 1):
        if "Noah-MP.4.0.1 restart file used:" in line and surf is None:
            surf = (lineno, line.split("Noah-MP.4.0.1 restart file used:", 1)[1].strip())
        elif "Reading perturbations restart file" in line and pert is None:
            pert = (lineno, line.split("Reading perturbations restart file", 1)[1].strip())
        elif "Number of ensembles per tile" in line and n_ens_log is None:
            n_ens_log = line.strip()
    return {
        "log_source": log_src,
        "surf_line": surf[0] if surf else None,
        "surf_path_logged": surf[1] if surf else "non vérifiable",
        "pert_line": pert[0] if pert else None,
        "pert_path_logged": pert[1] if pert else "none / non vérifiable",
    }


def inspect_restart_file(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "resolved_path": "MISSING / non vérifiable",
            "mtime_utc": "non vérifiable",
            "nc_history": "non vérifiable",
            "sha256": "non vérifiable",
            "size_bytes": -1,
            "n_members": -1,
        }
    stat = path.stat()
    real_p = Path(os.path.realpath(path))
    info = {
        "resolved_path": str(real_p.relative_to(NOAHMP)),
        "mtime_utc": dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.timezone.utc).isoformat(),
        "nc_history": "N/A (binary)",
        "sha256": sha256_file(path),
        "size_bytes": stat.st_size,
        "n_members": -1,
    }
    if path.suffix == ".nc":
        with nc.Dataset(path) as ds:
            ntiles = len(ds.dimensions["ntiles"])
            info["n_members"] = ntiles // N_CELLS
            info["nc_history"] = str(getattr(ds, "history", "N/A"))
    elif path.suffix == ".bin":
        # Each unformatted big-endian record for 16030*n_ens float32/int32 is 4 + 4*ntiles + 4 bytes
        # Check first 4-byte record length marker
        with path.open("rb") as fh:
            rec_bytes = int.from_bytes(fh.read(4), byteorder="big")
        ntiles = rec_bytes // 4
        if ntiles % N_CELLS == 0:
            info["n_members"] = ntiles // N_CELLS
    return info


def load_rst_reshaped(path: Path, var_names: list[str]) -> tuple[dict[str, np.ndarray], int]:
    """Load restart variables reshaped to (..., N_CELLS, n_ens) as float64."""
    out: dict[str, np.ndarray] = {}
    with nc.Dataset(path) as ds:
        ntiles = len(ds.dimensions["ntiles"])
        n_ens = ntiles // N_CELLS
        for v in var_names:
            arr = np.asarray(ds.variables[v][:], dtype=np.float64)
            if arr.ndim == 2:
                # (nlev, ntiles) -> (nlev, N_CELLS, n_ens)
                out[v] = arr.reshape(arr.shape[0], N_CELLS, n_ens)
            elif arr.ndim == 1:
                out[v] = arr.reshape(N_CELLS, n_ens)
            else:
                out[v] = arr
    return out, n_ens


def read_config_restarts(cfg_path: Path) -> tuple[str, str]:
    surf = "ABSENT"
    pert = "ABSENT"
    if not cfg_path.exists():
        return surf, pert
    for line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("Noah-MP.4.0.1 restart file:"):
            surf = s.split(":", 1)[1].strip().strip('"')
        elif s.startswith("Perturbations restart filename:"):
            pert = s.split(":", 1)[1].strip().strip('"')
    return surf, pert


def audit_b1() -> list[dict[str, Any]]:
    """B1: Actual surface and perturbation restarts read according to LIS logs + initial lis.config."""
    # (run_id, rel_dir, log_member_pattern, init_cfg_rel)
    specs = [
        ("SPINUP_OPL_2005", "spinup_reference_2005_2015/SPINUP_OPL", "2005", "generated/configs/lis_spinup_2005.config"),
        ("ENS_OPL_2015", "spinup_reference_2005_2015/ENS_OPL_2015", None, "generated/configs/lis_ens_opl_2015_2015.config"),
        ("SPINUP_DA_2015-04", "spinup_reference_2005_2015/SPINUP_DA", "2015-04", "generated/configs/lis_assim_2015-04.config"),
        ("SPINUP_DA_2015-12", "spinup_reference_2005_2015/SPINUP_DA", "2015-12", "generated/configs/lis_assim_2015-12.config"),
        ("OPL_2016-01", "smap_assimilation_2016_2020/OPL_noirr_2016_2020", "2016-01", "generated/configs/lis_opl_noirr_2016-01.config"),
        ("DA_nocdf_2016-01", "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", "2016-01", "generated/configs/lis_DA_SMAP_nocdf_noirr_2016-01.config"),
        ("DA_nocdf_2017-01", "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", "2017-01", "generated/configs/lis_DA_SMAP_nocdf_noirr_2017-01.config"),
        ("DA_nocdf_2018-01", "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", "2018-01", "generated/configs/lis_DA_SMAP_nocdf_noirr_2018-01.config"),
        ("DA_cdf_2016-01", "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020", "2016-01", "generated/configs/lis_DA_SMAP_cdf_noirr_2016-01.config"),
        ("DA_cdf_2017-01", "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020", "2017-01", "generated/configs/lis_DA_SMAP_cdf_noirr_2017-01.config"),
        ("DA_cdf_2018-01", "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020", "2018-01", "generated/configs/lis_DA_SMAP_cdf_noirr_2018-01.config"),
        ("OL_DAIC_2017", "smap_assimilation_2016_2020/sensitivity_2017/OL_DAIC_2017", None, "config/lis_OL_DAIC_2017.config"),
        ("ENS_OPL_2017", "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017", "lislog_ENS_OPL_2017.0000", "config/lis_ENS_OPL_2017.config"),
        ("DA_nocdf_nowilt_2017", "smap_assimilation_2016_2020/sensitivity_2017/DA_nocdf_nowilt_2017", "lislog_DA_nocdf_nowilt_2017.0000", "config/lis_DA_nocdf_nowilt_2017.config"),
        ("OL_DAIC_2018", "smap_assimilation_2016_2020/sensitivity_2018/OL_DAIC_2018", None, "config/lis_OL_DAIC_2018.config"),
        ("ENS_OPL_2018", "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018", "lislog_ENS_OPL_2018.0000", "config/lis_ENS_OPL_2018.config"),
        ("ENS_OPL_2018_jun", "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018", "restart", "config/lis_ENS_OPL_2018_restart_jun.config"),
        ("ENS_corr_2018", "smap_assimilation_2016_2020/sensitivity_2018/ENS_corr_2018", "lislog_ENS_corr_2018.0000", "config/lis_ENS_corr_2018.config"),
        ("DA_nocdf_nowilt_2018", "smap_assimilation_2016_2020/sensitivity_2018/DA_nocdf_nowilt_2018", "lislog_DA_nocdf_nowilt_2018.0000", "config/lis_DA_nocdf_nowilt_2018.config"),
        ("DA_nocdf_nowilt_2018_jun", "smap_assimilation_2016_2020/sensitivity_2018/DA_nocdf_nowilt_2018", "restart", "config/lis_DA_nocdf_nowilt_2018_restart_jun.config"),
        ("DA_corr_2018", "smap_assimilation_2016_2020/sensitivity_2018/DA_corr_2018", "lislog_DA_corr_2018.0000", "config/lis_DA_corr_2018.config"),
        ("ENS_NOSTATE_201803", "smap_assimilation_2016_2020/sensitivity_2018/ENS_NOSTATE_201803", None, "config/lis_ENS_NOSTATE_201803.config"),
        ("ENS_STATE_201803", "smap_assimilation_2016_2020/sensitivity_2018/ENS_STATE_201803", None, "config/lis_ENS_STATE_201803.config"),
        ("ENS_STATE_201803_noRyu", "smap_assimilation_2016_2020/sensitivity_2018/ENS_STATE_201803_noRyu", None, "config/lis_ENS_STATE_201803_noRyu.config"),
        ("ENS_FORC_201803", "smap_assimilation_2016_2020/sensitivity_2018/ENS_FORC_201803", None, "config/lis_ENS_FORC_201803.config"),
        ("ENS_FORC_201803_noRyu", "smap_assimilation_2016_2020/sensitivity_2018/ENS_FORC_201803_noRyu", None, "config/lis_ENS_FORC_201803_noRyu.config"),
        ("diag_ENS_STATE_201803", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_STATE_201803", None, "config/lis_ENS_STATE_201803.config"),
        ("diag_ENS_STATE_201803_noRyu", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_STATE_201803_noRyu", None, "config/lis_ENS_STATE_201803_noRyu.config"),
        ("diag_ENS_FORC_201803", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_FORC_201803", None, "config/lis_ENS_FORC_201803.config"),
        ("diag_ENS_FORC_201803_noRyu", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_FORC_201803_noRyu", None, "config/lis_ENS_FORC_201803_noRyu.config"),
        ("DA_nocdf_201803_diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/DA_nocdf_201803_diag", None, "config/lis.config"),
        ("DA_cdf_201803_diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/DA_cdf_201803_diag", None, "config/lis.config"),
        ("DA_corr_201803_diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/DA_corr_201803_diag", None, "config/lis.config"),
    ]

    records = []
    for run_id, rel_dir, pat, cfg_rel in specs:
        run_dir = NM / rel_dir
        log_src, text = read_log_text_for_pattern(run_dir, pat)
        ext = extract_restarts_from_log(log_src, text)
        surf_p = resolve_legacy_path(ext["surf_path_logged"])
        pert_p = resolve_legacy_path(ext["pert_path_logged"])
        surf_info = inspect_restart_file(surf_p)
        pert_info = inspect_restart_file(pert_p)

        cfg_surf_raw, cfg_pert_raw = read_config_restarts(run_dir / cfg_rel)
        cfg_surf_p = resolve_legacy_path(cfg_surf_raw)
        cfg_pert_p = resolve_legacy_path(cfg_pert_raw)
        cfg_surf_info = inspect_restart_file(cfg_surf_p)
        cfg_pert_info = inspect_restart_file(cfg_pert_p)
        overwritten = (cfg_surf_info["sha256"] != surf_info["sha256"]) and (cfg_surf_info["sha256"] != "non vérifiable")

        records.append({
            "run_id": run_id,
            "log_source": ext["log_source"],
            "log_overwritten_by_resume": overwritten,
            "surf_log_line": ext["surf_line"],
            "surf_path_logged": ext["surf_path_logged"],
            "surf_resolved_logged": surf_info["resolved_path"],
            "surf_sha256_logged": surf_info["sha256"],
            "surf_resolved": cfg_surf_info["resolved_path"] if overwritten else surf_info["resolved_path"],
            "surf_mtime_utc": cfg_surf_info["mtime_utc"] if overwritten else surf_info["mtime_utc"],
            "surf_nc_history": cfg_surf_info["nc_history"] if overwritten else surf_info["nc_history"],
            "surf_sha256": cfg_surf_info["sha256"] if overwritten else surf_info["sha256"],
            "surf_n_members": cfg_surf_info["n_members"] if overwritten else surf_info["n_members"],
            "pert_log_line": ext["pert_line"],
            "pert_path_logged": ext["pert_path_logged"],
            "pert_resolved_logged": pert_info["resolved_path"],
            "pert_sha256_logged": pert_info["sha256"],
            "pert_resolved": cfg_pert_info["resolved_path"] if overwritten else pert_info["resolved_path"],
            "pert_mtime_utc": cfg_pert_info["mtime_utc"] if overwritten else pert_info["mtime_utc"],
            "pert_sha256": cfg_pert_info["sha256"] if overwritten else pert_info["sha256"],
            "pert_n_members": cfg_pert_info["n_members"] if overwritten else pert_info["n_members"],
        })
    return records


def audit_b2(b1_records: list[dict[str, Any]]) -> pd.DataFrame:
    """B2: Member-by-member max abs difference per variable across requested pairs."""
    b1_map = {r["run_id"]: r for r in b1_records}
    vars_check = ["SMC", "SH2O", "SNEQV", "SNOWH", "WA", "WT", "ZWT", "CANLIQ", "CANICE", "CANWAT", "LAI"]

    pairs = [
        ("DA_cdf_2016-01", "DA_nocdf_2016-01", "2016-01-01", "member_by_member"),
        ("ENS_OPL_2017", "DA_nocdf_2017-01", "2017-01-01", "member_by_member"),
        ("DA_nocdf_nowilt_2017", "DA_nocdf_2017-01", "2017-01-01", "member_by_member"),
        ("OL_DAIC_2017", "DA_nocdf_2017-01", "2017-01-01", "vs_ens_mean"),
        ("ENS_OPL_2018", "DA_nocdf_2018-01", "2018-01-01", "member_by_member"),
        ("ENS_corr_2018", "DA_nocdf_2018-01", "2018-01-01", "member_by_member"),
        ("DA_nocdf_nowilt_2018", "DA_nocdf_2018-01", "2018-01-01", "member_by_member"),
        ("DA_corr_2018", "DA_nocdf_2018-01", "2018-01-01", "member_by_member"),
        ("OL_DAIC_2018", "DA_nocdf_2018-01", "2018-01-01", "vs_ens_mean"),
        ("DA_cdf_2018-01", "DA_nocdf_2018-01", "2018-01-01", "member_by_member"),
        ("ENS_NOSTATE_201803", "ENS_STATE_201803", "2018-02-28 23:45", "member_by_member"),
        ("ENS_FORC_201803", "ENS_STATE_201803", "2018-02-28 23:45", "member_by_member"),
    ]

    cache_data: dict[str, tuple[dict[str, np.ndarray], int]] = {}
    rows = []

    for run_a, run_b, date_lbl, mode in pairs:
        ra, rb = b1_map[run_a], b1_map[run_b]
        pa = NOAHMP / ra["surf_resolved"]
        pb = NOAHMP / rb["surf_resolved"]
        same_sha = (ra["surf_sha256"] == rb["surf_sha256"])

        for p_str, p_obj in [(ra["surf_resolved"], pa), (rb["surf_resolved"], pb)]:
            if p_str not in cache_data:
                cache_data[p_str] = load_rst_reshaped(p_obj, vars_check)
        da, na = cache_data[ra["surf_resolved"]]
        db, nb = cache_data[rb["surf_resolved"]]

        for v in vars_check:
            va = da[v]
            vb = db[v]
            if v in ("SMC", "SH2O"):
                for lev in range(4):
                    a = va[lev]
                    b = vb[lev]
                    if mode == "vs_ens_mean":
                        a = a.mean(axis=-1)
                        b = b.mean(axis=-1)
                    diff = a - b
                    rows.append({
                        "run_a": run_a,
                        "run_b": run_b,
                        "init_date": date_lbl,
                        "comparison_mode": mode,
                        "same_restart_sha256": same_sha,
                        "variable": f"{v}_L{lev+1}",
                        "max_abs_diff": float(np.max(np.abs(diff))),
                        "mean_abs_diff": float(np.mean(np.abs(diff))),
                        "mean_diff_a_minus_b": float(np.mean(diff)),
                        "n_nonzero_diffs": int(np.sum(np.abs(diff) > 0)),
                        "file_a": ra["surf_resolved"],
                        "file_b": rb["surf_resolved"],
                    })
            else:
                a = va
                b = vb
                if mode == "vs_ens_mean":
                    a = a.mean(axis=-1)
                    b = b.mean(axis=-1)
                diff = a - b
                rows.append({
                    "run_a": run_a,
                    "run_b": run_b,
                    "init_date": date_lbl,
                    "comparison_mode": mode,
                    "same_restart_sha256": same_sha,
                    "variable": v,
                    "max_abs_diff": float(np.max(np.abs(diff))),
                    "mean_abs_diff": float(np.mean(np.abs(diff))),
                    "mean_diff_a_minus_b": float(np.mean(diff)),
                    "n_nonzero_diffs": int(np.sum(np.abs(diff) > 0)),
                    "file_a": ra["surf_resolved"],
                    "file_b": rb["surf_resolved"],
                })

    return pd.DataFrame(rows)


def audit_b3_b5() -> tuple[pd.DataFrame, dict[str, Any]]:
    """B3: Run x member (1..20) storage table + ens stats; B5: SPINUP_DA / SPINUP_OPL spread."""
    rst_targets = [
        ("OPL_20160101 (SPINUP_OPL)", "2016-01-01", NM / "spinup_reference_2005_2015/SPINUP_OPL/restarts/LIS_RST_NOAHMP401_201601010000.d01.nc"),
        ("DA_20160101 (SPINUP_DA; DA_nocdf & DA_cdf)", "2016-01-01", NM / "spinup_reference_2005_2015/SPINUP_DA/restarts/surf/LIS_RST_NOAHMP401_201601010000.d01.nc"),
        ("OL_DAIC_20170101", "2017-01-01", NM / "smap_assimilation_2016_2020/sensitivity_2017/OL_DAIC_2017/restart/LIS_RST_NOAHMP401_201701010000.d01.nc"),
        ("DA_nocdf_20170101 (ENS_OPL & nowilt 2017)", "2017-01-01", NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201701010000.d01.nc"),
        ("DA_cdf_20170101", "2017-01-01", NM / "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201701010000.d01.nc"),
        ("OL_DAIC_20180101", "2018-01-01", NM / "smap_assimilation_2016_2020/sensitivity_2018/OL_DAIC_2018/restart/LIS_RST_NOAHMP401_201801010000.d01.nc"),
        ("DA_nocdf_20180101 (ENS_OPL/corr/nowilt/DA_corr 2018)", "2018-01-01", NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc"),
        ("DA_cdf_20180101", "2018-01-01", NM / "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc"),
        ("ENS_OPL_201802282345 (March 2018 ENS_*)", "2018-02-28 23:45", NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018/output/SURFACEMODEL/201802/LIS_RST_NOAHMP401_201802282345.d01.nc"),
        ("DA_nocdf_201803010000 (DA_nocdf_201803_diag)", "2018-03-01", NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201803010000.d01.nc"),
        ("DA_cdf_201803010000 (DA_cdf_201803_diag)", "2018-03-01", NM / "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201803010000.d01.nc"),
        ("DA_corr_201802282345 (DA_corr_201803_diag)", "2018-02-28 23:45", NM / "smap_assimilation_2016_2020/sensitivity_2018/DA_corr_2018/output/SURFACEMODEL/201802/LIS_RST_NOAHMP401_201802282345.d01.nc"),
    ]

    rows = []
    spinup_spread: dict[str, Any] = {}

    for label, date_lbl, path in rst_targets:
        if not path.exists():
            print(f"[WARN] Missing restart {path}")
            continue
        data, n_ens = load_rst_reshaped(path, ["SMC", "SNEQV", "WA", "CANWAT"])
        smc = data["SMC"]       # (4, 16030, n_ens)
        sneqv = data["SNEQV"]   # (16030, n_ens)
        wa = data["WA"]         # (16030, n_ens)
        can = data["CANWAT"]    # (16030, n_ens)

        soil_mm = np.sum(smc * DZ_MM[:, None, None], axis=0)  # (16030, n_ens)
        stot_mm = soil_mm + sneqv + wa + can                  # (16030, n_ens)

        member_rows = []
        for m in range(n_ens):
            r = {
                "run_state": label,
                "init_date": date_lbl,
                "member": f"m{m+1:02d}",
                "smc_L1_m3m3": float(np.mean(smc[0, :, m])),
                "smc_L2_m3m3": float(np.mean(smc[1, :, m])),
                "smc_L3_m3m3": float(np.mean(smc[2, :, m])),
                "smc_L4_m3m3": float(np.mean(smc[3, :, m])),
                "soil_moist_mm": float(np.mean(soil_mm[:, m])),
                "snow_sneqv_mm": float(np.mean(sneqv[:, m])),
                "aquifer_wa_mm": float(np.mean(wa[:, m])),
                "canopy_canwat_mm": float(np.mean(can[:, m])),
                "total_storage_mm": float(np.mean(stot_mm[:, m])),
                "restart_file": str(path.relative_to(NOAHMP)),
            }
            member_rows.append(r)
            rows.append(r)

        if n_ens > 1:
            # Summary stats across member domain-means AND domain-mean of cell-level ensemble std
            df_m = pd.DataFrame(member_rows)
            num_cols = [
                "smc_L1_m3m3", "smc_L2_m3m3", "smc_L3_m3m3", "smc_L4_m3m3",
                "soil_moist_mm", "snow_sneqv_mm", "aquifer_wa_mm", "canopy_canwat_mm", "total_storage_mm",
            ]
            for stat_name, fn in [
                ("ens_mean", lambda s: float(s.mean())),
                ("ens_std_of_domain_means", lambda s: float(s.std(ddof=1))),
                ("ens_min_of_domain_means", lambda s: float(s.min())),
                ("ens_max_of_domain_means", lambda s: float(s.max())),
            ]:
                sr = {
                    "run_state": label,
                    "init_date": date_lbl,
                    "member": stat_name,
                    "restart_file": str(path.relative_to(NOAHMP)),
                }
                for col in num_cols:
                    sr[col] = fn(df_m[col])
                rows.append(sr)

            # Domain-mean of per-cell ensemble std (true local ensemble spread!)
            sr_cell = {
                "run_state": label,
                "init_date": date_lbl,
                "member": "domain_mean_cell_ens_std",
                "smc_L1_m3m3": float(np.mean(np.std(smc[0], axis=1, ddof=1))),
                "smc_L2_m3m3": float(np.mean(np.std(smc[1], axis=1, ddof=1))),
                "smc_L3_m3m3": float(np.mean(np.std(smc[2], axis=1, ddof=1))),
                "smc_L4_m3m3": float(np.mean(np.std(smc[3], axis=1, ddof=1))),
                "soil_moist_mm": float(np.mean(np.std(soil_mm, axis=1, ddof=1))),
                "snow_sneqv_mm": float(np.mean(np.std(sneqv, axis=1, ddof=1))),
                "aquifer_wa_mm": float(np.mean(np.std(wa, axis=1, ddof=1))),
                "canopy_canwat_mm": float(np.mean(np.std(can, axis=1, ddof=1))),
                "total_storage_mm": float(np.mean(np.std(stot_mm, axis=1, ddof=1))),
                "restart_file": str(path.relative_to(NOAHMP)),
            }
            rows.append(sr_cell)

            if "SPINUP_DA" in label:
                # B5 detailed spread metrics on 2016-01-01
                for lev in range(4):
                    cell_std = np.std(smc[lev], axis=1, ddof=1)
                    cell_rng = np.max(smc[lev], axis=1) - np.min(smc[lev], axis=1)
                    spinup_spread[f"SMC_L{lev+1}"] = {
                        "mean_cell_std_m3m3": float(np.mean(cell_std)),
                        "median_cell_std_m3m3": float(np.median(cell_std)),
                        "p95_cell_std_m3m3": float(np.percentile(cell_std, 95)),
                        "max_cell_std_m3m3": float(np.max(cell_std)),
                        "mean_cell_range_m3m3": float(np.mean(cell_rng)),
                        "member_means_std_m3m3": float(np.std(np.mean(smc[lev], axis=0), ddof=1)),
                        "m20_minus_mean_m3m3": float(np.mean(smc[lev, :, 19]) - np.mean(smc[lev])),
                        "m10_minus_mean_m3m3": float(np.mean(smc[lev, :, 9]) - np.mean(smc[lev])),
                    }
                spinup_spread["WA_mm"] = {
                    "mean_cell_std_mm": float(np.mean(np.std(wa, axis=1, ddof=1))),
                    "max_cell_std_mm": float(np.max(np.std(wa, axis=1, ddof=1))),
                }
                spinup_spread["S_total_mm"] = {
                    "mean_cell_std_mm": float(np.mean(np.std(stot_mm, axis=1, ddof=1))),
                    "max_cell_std_mm": float(np.max(np.std(stot_mm, axis=1, ddof=1))),
                }

    return pd.DataFrame(rows), spinup_spread


def audit_b4() -> dict[str, Any]:
    """B4: Forensic provenance of OL_DAIC_2017 and OL_DAIC_2018 restarts & 2018 spatial anomaly."""
    with nc.Dataset(LIS_INPUT) as ds:
        landmask = np.asarray(ds["LANDMASK"][:]).squeeze() > 0.5
        tex_2d = np.argmax(np.asarray(ds["TEXTURE"][:]), axis=0) + 1
        elev_2d = np.asarray(ds["ELEVATION"][:]).squeeze()
        lat_2d = np.asarray(ds["lat"][:])
        lon_2d = np.asarray(ds["lon"][:])
    # Map tile index 0..16029 to (row, col) matching restart lat/lon
    results: dict[str, Any] = {}

    for yr in (2017, 2018):
        ol_daic_p = NM / f"smap_assimilation_2016_2020/sensitivity_{yr}/OL_DAIC_{yr}/restart/LIS_RST_NOAHMP401_{yr}01010000.d01.nc"
        da_rst_p = NM / f"smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_{yr}01010000.d01.nc"
        da_prev_p = NM / f"smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/output/{yr-1}-12/SURFACEMODEL/{yr-1}12/LIS_RST_NOAHMP401_{yr-1}12312345.d01.nc"
        opl_rst_p = NM / f"smap_assimilation_2016_2020/OPL_noirr_2016_2020/restarts/LIS_RST_NOAHMP401_{yr}01010000.d01.nc"

        with nc.Dataset(ol_daic_p) as ds_ol, nc.Dataset(da_rst_p) as ds_da, nc.Dataset(opl_rst_p) as ds_opl:
            ol_hist = str(getattr(ds_ol, "history", ""))
            da_hist = str(getattr(ds_da, "history", ""))
            opl_hist = str(getattr(ds_opl, "history", ""))
            lat_tile = np.asarray(ds_ol["lat"][:], dtype=np.float64)
            lon_tile = np.asarray(ds_ol["lon"][:], dtype=np.float64)

            # Test every variable in OL_DAIC against: DA mean, DA median, DA member m (1..20), OPL
            var_matches: dict[str, Any] = {}
            for v in ds_ol.variables:
                if v in ("lat", "lon", "time"):
                    continue
                a_ol = np.asarray(ds_ol[v][:], dtype=np.float64)
                a_da = np.asarray(ds_da[v][:], dtype=np.float64)
                a_opl = np.asarray(ds_opl[v][:], dtype=np.float64)
                if a_ol.ndim == 1:
                    a_da_r = a_da.reshape(N_CELLS, 20)
                else:
                    a_da_r = a_da.reshape(a_ol.shape[0], N_CELLS, 20)

                err_mean = float(np.max(np.abs(a_ol - np.mean(a_da_r, axis=-1))))
                err_med = float(np.max(np.abs(a_ol - np.median(a_da_r, axis=-1))))
                err_opl = float(np.max(np.abs(a_ol - a_opl)))
                member_errs = [float(np.max(np.abs(a_ol - a_da_r[..., m]))) for m in range(20)]
                best_m = int(np.argmin(member_errs)) + 1
                best_m_err = member_errs[best_m - 1]
                # Classify best match
                cands = {"da_ens_mean": err_mean, "da_ens_median": err_med, "opl_restart": err_opl, f"da_member_{best_m:02d}": best_m_err}
                best_src = min(cands, key=cands.get)
                var_matches[v] = {
                    "max_abs_vs_da_mean": err_mean,
                    "max_abs_vs_da_median": err_med,
                    "max_abs_vs_opl": err_opl,
                    "best_member": best_m,
                    "max_abs_vs_best_member": best_m_err,
                    "best_hypothesis": best_src,
                    "best_err": cands[best_src],
                }

            # Also check DA 23:45 previous day if it exists
            prev_check = None
            if da_prev_p.exists():
                with nc.Dataset(da_prev_p) as ds_prev:
                    wa_prev = np.asarray(ds_prev["WA"][:], dtype=np.float64).reshape(N_CELLS, 20)
                    smc_prev = np.asarray(ds_prev["SMC"][:], dtype=np.float64).reshape(4, N_CELLS, 20)
                    wa_ol = np.asarray(ds_ol["WA"][:], dtype=np.float64)
                    smc_ol = np.asarray(ds_ol["SMC"][:], dtype=np.float64)
                    prev_check = {
                        "path": str(da_prev_p.relative_to(NOAHMP)),
                        "wa_max_abs_vs_prev_mean": float(np.max(np.abs(wa_ol - np.mean(wa_prev, axis=1)))),
                        "smc_max_abs_vs_prev_mean": float(np.max(np.abs(smc_ol - np.mean(smc_prev, axis=2)))),
                    }

            # Detailed storage difference OL_DAIC - DA_nocdf_ens_mean
            smc_ol = np.asarray(ds_ol["SMC"][:], dtype=np.float64)
            sneqv_ol = np.asarray(ds_ol["SNEQV"][:], dtype=np.float64)
            wa_ol = np.asarray(ds_ol["WA"][:], dtype=np.float64)
            can_ol = np.asarray(ds_ol["CANWAT"][:], dtype=np.float64)
            wt_ol = np.asarray(ds_ol["WT"][:], dtype=np.float64)
            zwt_ol = np.asarray(ds_ol["ZWT"][:], dtype=np.float64)

            smc_da_m = np.mean(np.asarray(ds_da["SMC"][:], dtype=np.float64).reshape(4, N_CELLS, 20), axis=2)
            sneqv_da_m = np.mean(np.asarray(ds_da["SNEQV"][:], dtype=np.float64).reshape(N_CELLS, 20), axis=1)
            wa_da_m = np.mean(np.asarray(ds_da["WA"][:], dtype=np.float64).reshape(N_CELLS, 20), axis=1)
            can_da_m = np.mean(np.asarray(ds_da["CANWAT"][:], dtype=np.float64).reshape(N_CELLS, 20), axis=1)
            wt_da_m = np.mean(np.asarray(ds_da["WT"][:], dtype=np.float64).reshape(N_CELLS, 20), axis=1)
            zwt_da_m = np.mean(np.asarray(ds_da["ZWT"][:], dtype=np.float64).reshape(N_CELLS, 20), axis=1)

            d_soil = np.sum((smc_ol - smc_da_m) * DZ_MM[:, None], axis=0)
            d_snow = sneqv_ol - sneqv_da_m
            d_wa = wa_ol - wa_da_m
            d_can = can_ol - can_da_m
            d_tot = d_soil + d_snow + d_wa + d_can

            abs_tot = np.abs(d_tot)
            n_gt1 = int(np.sum(abs_tot > 1.0))
            n_gt10 = int(np.sum(abs_tot > 10.0))
            n_gt50 = int(np.sum(abs_tot > 50.0))
            n_gt1_wa = int(np.sum(np.abs(d_wa) > 1.0))
            n_gt1_soil = int(np.sum(np.abs(d_soil) > 1.0))
            n_gt1_snow = int(np.sum(np.abs(d_snow) > 1.0))

            # Map tile lat/lon to static texture and elevation
            r_idx = np.rint((lat_tile - 30.0) / 0.05).astype(int)
            c_idx = np.rint((lon_tile - (-10.0)) / 0.05).astype(int)
            tex_tile = tex_2d[r_idx, c_idx]
            elev_tile = elev_2d[r_idx, c_idx]

            top_idx = np.argsort(abs_tot)[::-1][:15]
            top_cells = []
            for idx in top_idx:
                top_cells.append({
                    "tile_idx": int(idx),
                    "lat": float(lat_tile[idx]),
                    "lon": float(lon_tile[idx]),
                    "texture": TEXTURE_NAMES.get(int(tex_tile[idx]), str(int(tex_tile[idx]))),
                    "elev_m": float(elev_tile[idx]),
                    "d_total_mm": float(d_tot[idx]),
                    "d_soil_mm": float(d_soil[idx]),
                    "d_snow_mm": float(d_snow[idx]),
                    "d_wa_mm": float(d_wa[idx]),
                    "d_can_mm": float(d_can[idx]),
                    "wa_oldaic": float(wa_ol[idx]),
                    "wa_da_mean": float(wa_da_m[idx]),
                    "wt_oldaic": float(wt_ol[idx]),
                    "wt_da_mean": float(wt_da_m[idx]),
                    "zwt_oldaic": float(zwt_ol[idx]),
                    "zwt_da_mean": float(zwt_da_m[idx]),
                })

            # Also check DA_nocdf restart vs member 1..20 for OL_DAIC's WA specifically
            wa_da_all = np.asarray(ds_da["WA"][:], dtype=np.float64).reshape(N_CELLS, 20)
            wa_opl = np.asarray(ds_opl["WA"][:], dtype=np.float64)
            # Check correlation of d_wa with wa_opl - wa_da_m
            same_as_opl_wa = int(np.sum(np.abs(wa_ol - wa_opl) < 1e-4))
            same_as_da_mean_wa = int(np.sum(np.abs(wa_ol - wa_da_m) < 1e-3))

            # Medoid forensic proof: test if OL_DAIC equals one exact DA_nocdf member per cell across ALL 47 vars
            smc_da_all = np.asarray(ds_da["SMC"][:], dtype=np.float64).reshape(4, N_CELLS, 20)
            wa_da_all = np.asarray(ds_da["WA"][:], dtype=np.float64).reshape(N_CELLS, 20)
            dist_med = np.sum(np.abs(smc_da_all - smc_ol[:, :, None]), axis=0) + np.abs(wa_da_all - wa_ol[:, None])
            chosen_m = np.argmin(dist_med, axis=1)
            n_cells_exact_member = int(np.sum(np.min(dist_med, axis=1) < 1e-6))
            n_vars_exact_medoid = 0
            n_vars_checked = 0
            for v in ds_ol.variables:
                if v in ("lat", "lon", "time"):
                    continue
                n_vars_checked += 1
                a_o = np.asarray(ds_ol[v][:], dtype=np.float64)
                a_d = np.asarray(ds_da[v][:], dtype=np.float64)
                a_p = a_d.reshape(N_CELLS, 20)[np.arange(N_CELLS), chosen_m] if a_o.ndim == 1 else a_d.reshape(a_o.shape[0], N_CELLS, 20)[:, np.arange(N_CELLS), chosen_m]
                if float(np.max(np.abs(a_o - a_p))) == 0.0:
                    n_vars_exact_medoid += 1
            soil_da_all = np.sum(smc_da_all * DZ_MM[:, None, None], axis=0)
            soil_err_all = np.abs(soil_da_all - soil_da_all.mean(axis=1, keepdims=True))
            chosen_soil_err = soil_err_all[np.arange(N_CELLS), chosen_m]
            min_soil_err = np.min(soil_err_all, axis=1)
            medoid_proof = {
                "n_cells_matching_exact_member": n_cells_exact_member,
                "n_vars_exact_zero_diff_across_all_cells": f"{n_vars_exact_medoid}/{n_vars_checked}",
                "n_cells_soil_column_medoid_within_1e4_mm": int(np.sum(np.abs(chosen_soil_err - min_soil_err) < 1e-4)),
                "max_chosen_minus_min_soil_err_mm": float(np.max(chosen_soil_err - min_soil_err)),
                "member_selection_counts_m1_to_m20": np.bincount(chosen_m, minlength=20).tolist(),
            }

            results[f"OL_DAIC_{yr}"] = {
                "ol_daic_file": str(ol_daic_p.relative_to(NOAHMP)),
                "medoid_forensic_proof": medoid_proof,
                "ol_daic_history": ol_hist,
                "da_nocdf_history": da_hist,
                "opl_history": opl_hist,
                "ol_daic_mtime_utc": dt.datetime.fromtimestamp(ol_daic_p.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
                "mean_d_total_mm": float(np.mean(d_tot)),
                "mean_d_soil_mm": float(np.mean(d_soil)),
                "mean_d_snow_mm": float(np.mean(d_snow)),
                "mean_d_wa_mm": float(np.mean(d_wa)),
                "mean_d_can_mm": float(np.mean(d_can)),
                "max_abs_d_total_mm": float(np.max(abs_tot)),
                "max_abs_d_soil_mm": float(np.max(np.abs(d_soil))),
                "max_abs_d_snow_mm": float(np.max(np.abs(d_snow))),
                "max_abs_d_wa_mm": float(np.max(np.abs(d_wa))),
                "n_cells_gt_1mm": n_gt1,
                "n_cells_gt_10mm": n_gt10,
                "n_cells_gt_50mm": n_gt50,
                "n_cells_gt_1mm_wa": n_gt1_wa,
                "n_cells_gt_1mm_soil": n_gt1_soil,
                "n_cells_gt_1mm_snow": n_gt1_snow,
                "n_cells_wa_exact_opl": same_as_opl_wa,
                "n_cells_wa_exact_da_mean": same_as_da_mean_wa,
                "prev_2345_check": prev_check,
                "top_15_cells": top_cells,
                "variable_hypotheses": var_matches,
            }

    return results


def main() -> None:
    print("[B1] Auditing surface & perturbation restarts actually logged by LIS...")
    b1_records = audit_b1()

    print("[B2] Computing member-by-member initial state differences...")
    df_b2 = audit_b2(b1_records)
    out_b2 = STEP1_DIR / "initial_state_differences.csv"
    df_b2.to_csv(out_b2, index=False)
    print(f"  -> Wrote {out_b2} ({len(df_b2)} rows)")

    print("[B3/B5] Computing run x member (1..20) storage table and SPINUP_DA spread...")
    df_b3, spinup_spread = audit_b3_b5()
    out_b3 = STEP1_DIR / "initial_states_by_member.csv"
    df_b3.to_csv(out_b3, index=False)
    print(f"  -> Wrote {out_b3} ({len(df_b3)} rows)")

    print("[B4] Forensic audit of OL_DAIC_2017 and OL_DAIC_2018 restarts...")
    b4_res = audit_b4()

    cache_path = CACHE_DIR / "step1_partB_audit.json"
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump({"B1_logged_restarts": b1_records, "B4_ol_daic_forensics": b4_res, "B5_spinup_da_spread": spinup_spread}, fh, indent=2)
    print(f"  -> Wrote {cache_path}")

    print("\n=== SUMMARY B4 (OL_DAIC) ===")
    for k, v in b4_res.items():
        print(f"  {k}: history='{v['ol_daic_history']}' (OPL='{v['opl_history']}', DA='{v['da_nocdf_history']}')")
        print(f"    mean d_tot={v['mean_d_total_mm']:.4f} mm (soil={v['mean_d_soil_mm']:.4f}, snow={v['mean_d_snow_mm']:.4f}, wa={v['mean_d_wa_mm']:.4f})")
        print(f"    max |d_tot|={v['max_abs_d_total_mm']:.4f} mm | cells >1/10/50 mm: {v['n_cells_gt_1mm']} / {v['n_cells_gt_10mm']} / {v['n_cells_gt_50mm']}")
        hyps = {}
        for vn, vm in v["variable_hypotheses"].items():
            h = vm["best_hypothesis"]
            hyps[h] = hyps.get(h, 0) + 1
        print(f"    variable best hypotheses counts: {hyps}")
        for vn in ("SMC", "SH2O", "WA", "WT", "ZWT", "SNEQV", "CANWAT", "LAI"):
            vm = v["variable_hypotheses"][vn]
            print(f"      {vn:7s}: vs_da_mean={vm['max_abs_vs_da_mean']:.6f} | vs_opl={vm['max_abs_vs_opl']:.6f} | best_m=m{vm['best_member']:02d} ({vm['max_abs_vs_best_member']:.6f}) -> {vm['best_hypothesis']}")


if __name__ == "__main__":
    main()
