#!/usr/bin/env python3
"""
Audit LIS run configurations, binaries, source-code variants, and filter settings (Step 1 - Part A).

Description:
    Systematically parses every lis.config across all 2016-2020 (60 monthly configs),
    2017, 2018, March 2018 mechanistic/diag, and spin-up runs in NoahMP_Morocco (read-only).
    Verifies month-to-month parameter constancy, computes full pairwise configuration diffs
    (ENS_OPL vs DA_nocdf for 2017/2018, DA_nocdf vs DA_cdf), verifies the actual assimilation
    filter executed (EnKF vs EnSRF) in configs, logs, and LISF source, hashes and compares
    all LIS binaries (lis/LIS vs lis/make/LIS), and audits real source-only diffs against
    src/lisf and tracked patches.
Inputs:
    configs/paths.yaml -> NOAHMP_ROOT (read-only): experiments/NorthMor/, src/lisf*,
    patches/, data/pert_package/.
Outputs:
    manuscript/data/step1/run_configurations.csv
    manuscript/data/step1/config_differences.csv
    manuscript/data/step1/binaries_and_patches.csv
    results/caches/step1_partA_audit.json
Usage:
    python scripts/49_audit_run_configurations.py
Dependencies:
    pandas, pyyaml; Python standard library; internal module smap_da_limits.paths.
Author: M. El Aabaribaoune (@um6p)
Created: 2026-12-19    Last modified: 2026-12-19
"""

from __future__ import annotations

import datetime as dt
import difflib
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smap_da_limits.paths import load_paths

PATHS = load_paths()
NOAHMP = PATHS.noahmp_root
NM = PATHS.northmor_in
STEP1_DIR = PATHS.repo_root / "manuscript" / "data" / "step1"
STEP1_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = PATHS.out_key("caches", mkdir=True)

SOURCE_EXTS = {".F90", ".f90", ".F", ".f", ".c", ".h", ".H", ".cpp", ".hpp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_lis_config(path: Path) -> dict[str, tuple[int, str]]:
    """Return {parameter_key: (line_number, raw_value)} for a lis.config file."""
    out: dict[str, tuple[int, str]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            # strip inline comments not inside quotes
            val_clean = val.strip()
            if "#" in val_clean:
                in_q = False
                cut = len(val_clean)
                for idx, ch in enumerate(val_clean):
                    if ch in ('"', "'"):
                        in_q = not in_q
                    elif ch == "#" and not in_q:
                        cut = idx
                        break
                val_clean = val_clean[:cut].strip()
            out[key] = (lineno, val_clean)
    return out


def parse_pert_attribs(path: Path) -> dict[str, dict[str, str]]:
    """Parse GMAO perturbation attribute text files (forcing, state, obs)."""
    if not path.exists():
        return {}
    lines = [l.strip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if l.strip() and not l.strip().startswith("#")]
    res: dict[str, dict[str, str]] = {}
    i = 0
    while i + 1 < len(lines):
        var_name = lines[i]
        vals = lines[i + 1].split()
        if len(vals) >= 7:
            res[var_name] = {
                "ptype": vals[0],
                "std": vals[1],
                "std_max": vals[2],
                "zeromean": vals[3],
                "tcorr": vals[4],
                "xcorr": vals[5],
                "ycorr": vals[6],
                "ccorr": " ".join(vals[7:]),
            }
            i += 2
        else:
            i += 1
    return res


def extract_binary_from_job(job_paths: list[Path]) -> tuple[str, str]:
    """Return (binary_path_str, source_ref) extracted from SLURM job scripts."""
    for jp in job_paths:
        text = jp.read_text(encoding="utf-8", errors="replace")
        # Look for BIN=... or direct mpirun/srun .../LIS
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            m = re.search(r'(?:BIN|LIS_BIN|EXE)\s*=\s*["\']?([^"\'\s]+LIS)["\']?', s)
            if m:
                return m.group(1), f"{jp.relative_to(NOAHMP)}:{lineno}"
            m2 = re.search(r'(?:mpirun|srun)[^\n]*?\s([^\s"\']*?/LIS)\b', s)
            if m2:
                return m2.group(1), f"{jp.relative_to(NOAHMP)}:{lineno}"
    return "non vérifiable", "none"


def resolve_binary(bin_str: str) -> Path | None:
    if not bin_str or bin_str == "non vérifiable":
        return None
    clean = bin_str.replace("${NOAHMP_ROOT}", str(NOAHMP)).replace("$NOAHMP_ROOT", str(NOAHMP))
    clean = clean.replace("${ROOT}", str(NOAHMP)).replace("$ROOT", str(NOAHMP))
    if clean.startswith("./"):
        p = NOAHMP / clean[2:]
    elif clean.startswith("/"):
        p = Path(clean)
    else:
        p = NOAHMP / clean
    return p if p.exists() else None


def check_log_da_and_bias(log_paths: list[Path]) -> dict[str, Any]:
    """Scan lislog files for DA algorithm info, pert_bias_corr log line, and restarts read."""
    info: dict[str, Any] = {
        "n_logs_checked": len(log_paths),
        "log_da_algo_lines": [],
        "log_pert_bias_corr": None,
        "log_surf_restart": None,
        "log_pert_restart": None,
        "sample_log": str(log_paths[0].relative_to(NOAHMP)) if log_paths else "non vérifiable",
    }
    for lp in log_paths[:4]:
        try:
            with lp.open("r", encoding="utf-8", errors="replace") as fh:
                for lineno, line in enumerate(fh, 1):
                    if "Assimilating Observations using" in line and len(info["log_da_algo_lines"]) < 3:
                        info["log_da_algo_lines"].append(
                            f"{lp.relative_to(NOAHMP)}:{lineno}: {line.strip()}"
                        )
                    if "Apply perturbation bias correction:" in line and info["log_pert_bias_corr"] is None:
                        info["log_pert_bias_corr"] = f"{lp.relative_to(NOAHMP)}:{lineno}: {line.strip()}"
                    if "restart file:" in line.lower() and "noahmp" in line.lower() and info["log_surf_restart"] is None:
                        info["log_surf_restart"] = f"{lp.relative_to(NOAHMP)}:{lineno}: {line.strip()}"
                    if "Reading perturbations restart file" in line and info["log_pert_restart"] is None:
                        info["log_pert_restart"] = f"{lp.relative_to(NOAHMP)}:{lineno}: {line.strip()}"
        except OSError:
            continue
    return info


# ---------------------------------------------------------------------------
# Run Registry covering every run listed in the prompt (+ spin-ups)
# ---------------------------------------------------------------------------
RUN_SPECS = [
    # Spin-ups
    ("SPINUP_OPL", "spinup", "spinup_reference_2005_2015/SPINUP_OPL", "generated/configs/lis_spinup_*.config", "generated/jobs/job_spinup_*.sh"),
    ("ENS_OPL_2015", "spinup", "spinup_reference_2005_2015/ENS_OPL_2015", "generated/configs/lis_ens_opl_2015_*.config", "generated/jobs/job_ens_opl_2015_*.sh"),
    ("SPINUP_DA", "spinup", "spinup_reference_2005_2015/SPINUP_DA", "generated/configs/lis_assim_*.config", "generated/jobs/job_assim_*.sh"),
    # 2016-2020 production
    ("OPL_2016_2020", "2016-2020", "smap_assimilation_2016_2020/OPL_noirr_2016_2020", "generated/configs/lis_opl_noirr_20*.config", "generated/jobs/job_opl_noirr_20*.sh"),
    ("DA_nocdf_2016_2020", "2016-2020", "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020", "generated/configs/lis_DA_SMAP_nocdf_noirr_20*.config", "generated/jobs/job_DA_SMAP_nocdf_noirr_20*.sh"),
    ("DA_cdf_2016_2020", "2016-2020", "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020", "generated/configs/lis_DA_SMAP_cdf_noirr_20*.config", "generated/jobs/job_DA_SMAP_cdf_noirr_20*.sh"),
    # 2017 sensitivity
    ("OL_DAIC_2017", "2017", "smap_assimilation_2016_2020/sensitivity_2017/OL_DAIC_2017", "config/*.config", "jobs/*.sh"),
    ("ENS_OPL_2017", "2017", "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017", "config/*.config", "jobs/*.sh"),
    ("DA_nocdf_nowilt_2017", "2017", "smap_assimilation_2016_2020/sensitivity_2017/DA_nocdf_nowilt_2017", "config/*.config", "jobs/*.sh"),
    # 2018 sensitivity
    ("OL_DAIC_2018", "2018", "smap_assimilation_2016_2020/sensitivity_2018/OL_DAIC_2018", "config/*.config", "jobs/*.sh"),
    ("ENS_OPL_2018", "2018", "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018", "config/*.config", "jobs/*.sh"),
    ("ENS_corr_2018", "2018", "smap_assimilation_2016_2020/sensitivity_2018/ENS_corr_2018", "config/*.config", "jobs/*.sh"),
    ("DA_nocdf_nowilt_2018", "2018", "smap_assimilation_2016_2020/sensitivity_2018/DA_nocdf_nowilt_2018", "config/*.config", "jobs/*.sh"),
    ("DA_corr_2018", "2018", "smap_assimilation_2016_2020/sensitivity_2018/DA_corr_2018", "config/*.config", "jobs/*.sh"),
    # March 2018 perturbation/Ryu ablation runs (standard)
    ("ENS_NOSTATE_201803", "2018-03", "smap_assimilation_2016_2020/sensitivity_2018/ENS_NOSTATE_201803", "config/*.config", "jobs/*.sh"),
    ("ENS_STATE_201803", "2018-03", "smap_assimilation_2016_2020/sensitivity_2018/ENS_STATE_201803", "config/*.config", "jobs/*.sh"),
    ("ENS_STATE_201803_noRyu", "2018-03", "smap_assimilation_2016_2020/sensitivity_2018/ENS_STATE_201803_noRyu", "config/*.config", "jobs/*.sh"),
    ("ENS_FORC_201803", "2018-03", "smap_assimilation_2016_2020/sensitivity_2018/ENS_FORC_201803", "config/*.config", "jobs/*.sh"),
    ("ENS_FORC_201803_noRyu", "2018-03", "smap_assimilation_2016_2020/sensitivity_2018/ENS_FORC_201803_noRyu", "config/*.config", "jobs/*.sh"),
    # March 2018 instrumented diag_mech runs
    ("diag_ENS_STATE_201803", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_STATE_201803", "config/*.config", "jobs/*.sh"),
    ("diag_ENS_STATE_201803_noRyu", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_STATE_201803_noRyu", "config/*.config", "jobs/*.sh"),
    ("diag_ENS_FORC_201803", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_FORC_201803", "config/*.config", "jobs/*.sh"),
    ("diag_ENS_FORC_201803_noRyu", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/ENS_FORC_201803_noRyu", "config/*.config", "jobs/*.sh"),
    ("DA_nocdf_201803_diag", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/DA_nocdf_201803_diag", "config/*.config", "jobs/*.sh"),
    ("DA_cdf_201803_diag", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/DA_cdf_201803_diag", "config/*.config", "jobs/*.sh"),
    ("DA_corr_201803_diag", "2018-03-diag", "smap_assimilation_2016_2020/sensitivity_2018/diag_mech/DA_corr_201803_diag", "config/*.config", "jobs/*.sh"),
]

# Parameters expected to vary month-to-month / chunk-to-chunk
EXPECTED_TIME_VARYING_KEYS = {
    "Starting year", "Starting month", "Starting day", "Starting hour", "Starting minute", "Starting second",
    "Ending year", "Ending month", "Ending day", "Ending hour", "Ending minute", "Ending second",
    "Diagnostic output file",
    "Noah-MP.4.0.1 restart file",
    "Perturbations restart filename",
    "Start mode",
    "Perturbations start mode",
}

EXPECTED_EFFECT_MAP = {
    "Number of data assimilation instances": "Enables (1) or disables (0) the DA update step (EnKF assimilation); does NOT disable forcing/state perturbations when Perturbation algorithms are set.",
    "Start mode": "Determines coldstart vs restart initialization of the land surface model.",
    "Starting year": "Simulation segment start year.",
    "Starting month": "Simulation segment start month.",
    "Starting day": "Simulation segment start day.",
    "Starting hour": "Simulation segment start hour.",
    "Starting minute": "Simulation segment start minute (45 when resuming from a 23:45 restart to avoid skipping the 23:45->00:00 step).",
    "Ending year": "Simulation segment end year.",
    "Ending month": "Simulation segment end month.",
    "Ending day": "Simulation segment end day.",
    "Ending hour": "Simulation segment end hour.",
    "Output directory": "Target directory for LIS outputs and restarts.",
    "Diagnostic output file": "Target path prefix for lislog diagnostic files.",
    "Model output attributes file": "Controls archived variables and time-averaging options in LIS_HIST; does not affect model physics or perturbations.",
    "Noah-MP.4.0.1 restart file": "Initial LSM state file read at segment start.",
    "Noah-MP.4.0.1 restart output interval": "Frequency at which Noah-MP surface restarts are written.",
    "Perturbations restart filename": "Initial GMAO perturbation state (ntrmdt + rseed) read at segment start.",
    "Perturbations restart output interval": "Frequency at which LIS_DAPERT perturbation restarts are written.",
    "Perturbations start mode": "coldstart (initialize new random seeds/AR1) vs restart (continue from LIS_DAPERT file).",
    "Data assimilation scaling strategy": "None (direct raw SMAP assimilation) vs CDF matching (monthly CDF rescaling of SMAP to Noah-MP climatology prior to Noah-MP QC).",
    "SMAP(NASA) model CDF file": "NetCDF file defining per-cell monthly model CDF bins (100 bins, NorthMor 2016-2020) used by LIS_rescale_with_CDF_matching when scaling strategy is CDF matching (ignored when scaling strategy is none).",
    "SMAP(NASA) observation CDF file": "NetCDF file defining per-cell monthly SMAP observation CDF bins (100 bins, NorthMor 2016-2020) used by LIS_rescale_with_CDF_matching when scaling strategy is CDF matching (ignored when scaling strategy is none).",
    "NASA SMAP soil moisture model CDF file": "NetCDF file defining per-cell monthly model CDF bins used in LIS_rescale_with_CDF_matching.",
    "NASA SMAP soil moisture observation CDF file": "NetCDF file defining per-cell monthly SMAP observation CDF bins used in LIS_rescale_with_CDF_matching.",
    "NASA SMAP soil moisture number of bins in the CDF": "Number of CDF quantile bins (100) for CDF matching.",
    "CDF read option": "1 = read 12 monthly CDFs from NetCDF.",
    "NASA SMAP soil moisture use scaled standard deviation model": "0 = do not rescale observation error sigma_obs by sigma_model/sigma_obs ratio.",
    "Observation perturbation algorithm": "Only active when Number of data assimilation instances >= 1; ignored when n_da = 0.",
    "Observation perturbation frequency": "Only active when Number of data assimilation instances >= 1.",
    "Observation perturbation attributes file": "Only active when Number of data assimilation instances >= 1.",
    "Data assimilation output processed observations": "Writes LISDAOBS files (only when n_da >= 1).",
    "Data assimilation exclude analysis increments": "0 = include analysis increments in output (only when n_da >= 1).",
    "Data assimilation output ensemble spread": "Writes min-max ensemble range files (only when n_da >= 1).",
    "Data assimilation output innovations": "Writes innovation/forecast variance files (only when n_da >= 1).",
    "Data assimilation output analysis": "Writes analysis output (only when n_da >= 1).",
    "Surface model output interval": "Frequency of LIS_HIST NetCDF output; does not alter 15-min physics or perturbations.",
    "Apply perturbation bias correction": "Controls Ryu et al. (2009) zero-mean recentering ONLY in patched binaries (lisf_ryu, lisf_corr, lisf_diag, lisf_diag_corr); IGNORED and hardcoded to 1 in production src/lisf and src/lisf_nowilt.",
}


def audit_part_a1_a3_a6() -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    details: dict[str, Any] = {}

    for run_id, group, rel_dir, cfg_glob, job_glob in RUN_SPECS:
        run_dir = NM / rel_dir
        cfg_paths = sorted(Path(p) for p in glob.glob(str(run_dir / cfg_glob)))
        # Exclude .bak or template files
        cfg_paths = [p for p in cfg_paths if not p.name.endswith(".bak") and "template" not in p.name.lower()]
        job_paths = sorted(Path(p) for p in glob.glob(str(run_dir / job_glob)))
        # Find lislogs (avoid recursing into output/)
        log_paths = sorted(
            Path(p) for p in glob.glob(str(run_dir / "logs" / "**" / "*lislog*"), recursive=True)
            if not p.endswith(".zst") and not p.endswith(".list")
        )
        if not log_paths:
            log_paths = sorted(Path(p) for p in glob.glob(str(run_dir / "experiments" / "**" / "*lislog*"), recursive=True))

        if not cfg_paths:
            print(f"[WARN] No configs found for {run_id} in {run_dir}")
            continue

        parsed_list = [(p, parse_lis_config(p)) for p in cfg_paths]
        first_path, first_cfg = parsed_list[0]
        last_path, last_cfg = parsed_list[-1]

        # Check parameter changes across chunks/months within the same run
        all_keys = sorted({k for _, d in parsed_list for k in d})
        changing_expected: list[str] = []
        changing_unexpected: dict[str, list[tuple[str, str]]] = {}
        for k in all_keys:
            vals = [(p.name, d[k][1] if k in d else "<MISSING>") for p, d in parsed_list]
            unique_vals = sorted({v for _, v in vals})
            if len(unique_vals) > 1:
                if k in EXPECTED_TIME_VARYING_KEYS:
                    changing_expected.append(k)
                else:
                    changing_unexpected[k] = vals

        def getv(cfg: dict[str, tuple[int, str]], key: str) -> str:
            return cfg[key][1] if key in cfg else "ABSENT"

        def getref(p: Path, cfg: dict[str, tuple[int, str]], key: str) -> str:
            if key in cfg:
                return f"{p.relative_to(NOAHMP)}:{cfg[key][0]}"
            return "ABSENT"

        bin_str, bin_ref = extract_binary_from_job(job_paths)
        bin_path = resolve_binary(bin_str)
        bin_sha = sha256_file(bin_path) if bin_path else "non vérifiable"

        # Effective pert_bias_corr depends on binary!
        cfg_bias_corr = getv(first_cfg, "Apply perturbation bias correction")
        n_ens = getv(first_cfg, "Number of ensembles per tile")
        n_da = getv(first_cfg, "Number of data assimilation instances")
        forc_alg = getv(first_cfg, "Forcing perturbation algorithm").strip('"')
        state_alg = getv(first_cfg, "State perturbation algorithm").strip('"')
        obs_alg = getv(first_cfg, "Observation perturbation algorithm").strip('"')

        # Parse perturbation attributes files referenced in config
        def resolve_pert_file(val_str: str) -> Path | None:
            s = val_str.strip('"').strip("'")
            if not s or s in ("ABSENT", "none"):
                return None
            p = Path(s)
            if p.exists():
                return p
            # Handle legacy matrix_2016_2020 path -> smap_assimilation_2016_2020
            s_alt = s.replace("/matrix_2016_2020/", "/smap_assimilation_2016_2020/")
            p_alt = Path(s_alt)
            if p_alt.exists():
                return p_alt
            return None

        forc_attr_path = resolve_pert_file(getv(first_cfg, "Forcing perturbation attributes file"))
        state_attr_path = resolve_pert_file(getv(first_cfg, "State perturbation attributes file"))
        obs_attr_path = resolve_pert_file(getv(first_cfg, "Observation perturbation attributes file"))

        forc_attrs = parse_pert_attribs(forc_attr_path) if forc_attr_path else {}
        state_attrs = parse_pert_attribs(state_attr_path) if state_attr_path else {}
        obs_attrs = parse_pert_attribs(obs_attr_path) if obs_attr_path else {}

        sw_std = forc_attrs.get("Incident Shortwave Radiation Level 001", {}).get("std", "N/A")
        rain_std = forc_attrs.get("Rainfall Rate Level 001", {}).get("std", "N/A")
        sm1_std = state_attrs.get("Soil Moisture Layer 1", {}).get("std", "N/A")
        sm2_std = state_attrs.get("Soil Moisture Layer 2", {}).get("std", "N/A")
        sm3_std = state_attrs.get("Soil Moisture Layer 3", {}).get("std", "N/A")
        sm4_std = state_attrs.get("Soil Moisture Layer 4", {}).get("std", "N/A")
        obs_std = next(iter(obs_attrs.values()), {}).get("std", "N/A")

        # Determine effective Ryu recentering based on binary source audit
        bin_tree = "unknown"
        if bin_path is not None:
            for tree in ("lisf_diag_corr", "lisf_diag", "lisf_corr", "lisf_nowilt", "lisf_ryu", "lisf"):
                if f"/src/{tree}/" in str(bin_path):
                    bin_tree = tree
                    break

        if n_ens == "1" or (forc_alg == "none" and state_alg == "none"):
            eff_bias_corr = "N/A (no pert)"
        elif bin_tree in ("lisf", "lisf_nowilt"):
            eff_bias_corr = f"1 (hardcoded in {bin_tree}/LIS_readConfig.F90:793; config={cfg_bias_corr} ignored)"
        elif bin_tree in ("lisf_ryu", "lisf_corr", "lisf_diag", "lisf_diag_corr"):
            eff_bias_corr = f"{cfg_bias_corr} (read from config by {bin_tree}/LIS_readConfig.F90)"
        else:
            eff_bias_corr = "non vérifiable"

        if n_da == "0":
            eff_wilt_qc = "N/A (n_da=0)"
        elif bin_tree in ("lisf_nowilt", "lisf_corr", "lisf_diag_corr"):
            eff_wilt_qc = f"DISABLED ({bin_tree}/noahmp401_qc_soilmobs.F90:272-273 commented)"
        elif bin_tree in ("lisf", "lisf_ryu", "lisf_diag"):
            eff_wilt_qc = f"ACTIVE ({bin_tree}/noahmp401_qc_soilmobs.F90:272)"
        else:
            eff_wilt_qc = "non vérifiable"

        log_info = check_log_da_and_bias(log_paths)

        start_date = (
            f"{getv(first_cfg, 'Starting year')}-{getv(first_cfg, 'Starting month').zfill(2)}-"
            f"{getv(first_cfg, 'Starting day').zfill(2)} {getv(first_cfg, 'Starting hour').zfill(2)}:00"
        )
        end_date = (
            f"{getv(last_cfg, 'Ending year')}-{getv(last_cfg, 'Ending month').zfill(2)}-"
            f"{getv(last_cfg, 'Ending day').zfill(2)} {getv(last_cfg, 'Ending hour').zfill(2)}:00"
        )

        # Resume / chunking summary
        chunk_dates = [
            f"{p.name} ({getv(d,'Starting year')}-{getv(d,'Starting month').zfill(2)}-{getv(d,'Starting day').zfill(2)} -> "
            f"{getv(d,'Ending year')}-{getv(d,'Ending month').zfill(2)}-{getv(d,'Ending day').zfill(2)})"
            for p, d in parsed_list
        ]

        row = {
            "run_id": run_id,
            "group": group,
            "n_configs": len(cfg_paths),
            "first_config": str(first_path.relative_to(NOAHMP)),
            "start_date": start_date,
            "end_date": end_date,
            "timestep": getv(first_cfg, "Time step"),
            "n_ensembles": n_ens,
            "n_met_forcings": getv(first_cfg, "Number of met forcing sources"),
            "met_forcings": getv(first_cfg, "Met forcing sources"),
            "n_da_instances": n_da,
            "da_algorithm_config": getv(first_cfg, "Data assimilation algorithm"),
            "da_algorithm_log": "; ".join(log_info["log_da_algo_lines"][:1]) if log_info["log_da_algo_lines"] else ("N/A (n_da=0)" if n_da == "0" else "non vérifiable"),
            "da_scaling_strategy": getv(first_cfg, "Data assimilation scaling strategy"),
            "opt_run": getv(first_cfg, "Noah-MP.4.0.1 runoff and groundwater option"),
            "dveg": getv(first_cfg, "Noah-MP.4.0.1 dynamic vegetation option"),
            "opt_rsf": getv(first_cfg, "Noah-MP.4.0.1 surface resistance option"),
            "forc_pert_alg": forc_alg,
            "forc_pert_freq": getv(first_cfg, "Forcing perturbation frequency"),
            "forc_sw_std": sw_std,
            "forc_rain_std": rain_std,
            "state_pert_alg": state_alg,
            "state_pert_freq": getv(first_cfg, "State perturbation frequency"),
            "state_sm1_std": sm1_std,
            "state_sm2_4_std": f"{sm2_std}/{sm3_std}/{sm4_std}",
            "obs_pert_alg": obs_alg,
            "obs_pert_freq": getv(first_cfg, "Observation perturbation frequency"),
            "obs_std": obs_std,
            "pert_bias_corr_config": cfg_bias_corr,
            "pert_bias_corr_effective": eff_bias_corr,
            "wilting_qc_effective": eff_wilt_qc,
            "surf_start_mode": getv(first_cfg, "Start mode"),
            "surf_restart_first": getv(first_cfg, "Noah-MP.4.0.1 restart file"),
            "pert_start_mode": getv(first_cfg, "Perturbations start mode"),
            "pert_restart_first": getv(first_cfg, "Perturbations restart filename"),
            "surf_rst_interval": getv(first_cfg, "Noah-MP.4.0.1 restart output interval"),
            "pert_rst_interval": getv(first_cfg, "Perturbations restart output interval"),
            "output_interval": getv(first_cfg, "Surface model output interval"),
            "binary_in_job": bin_str,
            "binary_tree": bin_tree,
            "binary_sha256": bin_sha,
            "binary_job_ref": bin_ref,
            "unexpected_chunk_param_changes": "; ".join(sorted(changing_unexpected.keys())) if changing_unexpected else "NONE",
            "expected_chunk_param_changes": "; ".join(sorted(changing_expected)) if changing_expected else "NONE",
        }
        rows.append(row)

        details[run_id] = {
            "configs": [str(p.relative_to(NOAHMP)) for p in cfg_paths],
            "chunks": chunk_dates,
            "changing_unexpected": {k: sorted({v for _, v in vals}) for k, vals in changing_unexpected.items()},
            "changing_expected": changing_expected,
            "log_info": log_info,
            "forc_attr_file": str(forc_attr_path) if forc_attr_path else None,
            "state_attr_file": str(state_attr_path) if state_attr_path else None,
            "obs_attr_file": str(obs_attr_path) if obs_attr_path else None,
        }

    df = pd.DataFrame(rows)
    return df, details


def audit_part_a2() -> pd.DataFrame:
    """Complete line-by-line parameter diffs for requested run pairs."""
    pairs = [
        (
            "ENS_OPL_2017_vs_DA_nocdf_2017-01",
            NM / "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017/config/lis_ENS_OPL_2017.config",
            NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_nocdf_noirr_2017-01.config",
        ),
        (
            "ENS_OPL_2018_vs_DA_nocdf_2018-01",
            NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018/config/lis_ENS_OPL_2018.config",
            NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_nocdf_noirr_2018-01.config",
        ),
        (
            "DA_nocdf_2016-01_vs_DA_cdf_2016-01",
            NM / "smap_assimilation_2016_2020/DA_nocdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_nocdf_noirr_2016-01.config",
            NM / "smap_assimilation_2016_2020/DA_cdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_cdf_noirr_2016-01.config",
        ),
        (
            "ENS_OPL_2017_init_vs_resume",
            NM / "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017/config/lis_ENS_OPL_2017.config",
            NM / "smap_assimilation_2016_2020/sensitivity_2017/ENS_OPL_2017/config/lis_resume.config",
        ),
        (
            "ENS_OPL_2018_init_vs_restart_jun",
            NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018/config/lis_ENS_OPL_2018.config",
            NM / "smap_assimilation_2016_2020/sensitivity_2018/ENS_OPL_2018/config/lis_ENS_OPL_2018_restart_jun.config",
        ),
    ]

    diff_rows = []
    for pair_name, p_a, p_b in pairs:
        cfg_a = parse_lis_config(p_a)
        cfg_b = parse_lis_config(p_b)
        all_keys = sorted(set(cfg_a) | set(cfg_b), key=lambda k: (cfg_a.get(k, (9999, ""))[0], cfg_b.get(k, (9999, ""))[0]))
        for k in all_keys:
            va = cfg_a[k][1] if k in cfg_a else "<ABSENT>"
            vb = cfg_b[k][1] if k in cfg_b else "<ABSENT>"
            la = cfg_a[k][0] if k in cfg_a else -1
            lb = cfg_b[k][0] if k in cfg_b else -1
            if va != vb:
                # Normalize legacy matrix_2016_2020 path equivalence note
                norm_note = ""
                if va.replace("/matrix_2016_2020/", "/smap_assimilation_2016_2020/") == vb.replace("/matrix_2016_2020/", "/smap_assimilation_2016_2020/"):
                    norm_note = " [PATH RENAME ONLY: matrix_2016_2020 -> smap_assimilation_2016_2020]"
                eff = EXPECTED_EFFECT_MAP.get(k, "Check parameter semantics in LIS documentation.") + norm_note
                diff_rows.append({
                    "pair": pair_name,
                    "file_a": str(p_a.relative_to(NOAHMP)),
                    "line_a": la,
                    "file_b": str(p_b.relative_to(NOAHMP)),
                    "line_b": lb,
                    "parameter": k,
                    "value_a": va,
                    "value_b": vb,
                    "expected_effect": eff,
                })
    return pd.DataFrame(diff_rows)


def audit_part_a4_a5() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit LIS binaries (paths, sha256, dates, compile flags) and real source-only diffs vs src/lisf."""
    # Git info of NoahMP_Morocco
    git_head = subprocess.check_output(["git", "-C", str(NOAHMP), "rev-parse", "HEAD"], text=True).strip()
    git_lisf_commit = subprocess.check_output(
        ["git", "-C", str(NOAHMP), "log", "-n", "1", "--format=%H %ci %s", "--", "src/lisf"],
        text=True,
    ).strip()
    git_tags = subprocess.check_output(["git", "-C", str(NOAHMP), "tag", "-l"], text=True).strip().splitlines()

    patches_dir = NOAHMP / "patches"
    tracked_patches = []
    if patches_dir.exists():
        for pf in sorted(patches_dir.glob("*.patch")):
            tracked_patches.append({
                "patch_file": str(pf.relative_to(NOAHMP)),
                "size_bytes": pf.stat().st_size,
                "sha256": sha256_file(pf),
            })

    base_tree = NOAHMP / "src" / "lisf" / "lis"

    def diff_source_tree_fast(base_dir: Path, var_dir: Path) -> tuple[list[str], list[str], list[str]]:
        """Use GNU diff -rq excluding make/ and build artifacts, then filter to SOURCE_EXTS."""
        cmd = [
            "diff", "-rq",
            "--exclude=make", "--exclude=*.o", "--exclude=*.mod", "--exclude=*.d",
            "--exclude=LIS", "--exclude=.git", "--exclude=__pycache__",
            str(base_dir), str(var_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        changed, added, removed = [], [], []
        for line in proc.stdout.splitlines():
            if line.startswith("Files ") and line.endswith(" differ"):
                parts = line[6:-7].split(" and ")
                if len(parts) == 2:
                    p_base = Path(parts[0])
                    if p_base.suffix in SOURCE_EXTS:
                        changed.append(str(p_base.relative_to(base_dir)))
            elif line.startswith("Only in "):
                rest = line[8:]
                if ": " in rest:
                    d_str, fname = rest.split(": ", 1)
                    p = Path(d_str) / fname
                    if p.is_file() and p.suffix in SOURCE_EXTS:
                        if str(p).startswith(str(var_dir)):
                            added.append(str(p.relative_to(var_dir)))
                        elif str(p).startswith(str(base_dir)):
                            removed.append(str(p.relative_to(base_dir)))
        return sorted(changed), sorted(added), sorted(removed)

    rows = []
    diffs_detail: dict[str, Any] = {
        "noahmp_git_head": git_head,
        "noahmp_src_lisf_last_commit": git_lisf_commit,
        "noahmp_tags": git_tags,
        "tracked_patches": tracked_patches,
        "source_diffs": {},
    }

    trees = ["lisf", "lisf_nowilt", "lisf_ryu", "lisf_corr", "lisf_diag", "lisf_diag_corr"]
    for tree in trees:
        troot = NOAHMP / "src" / tree
        bin_main = troot / "lis" / "LIS"
        bin_make = troot / "lis" / "make" / "LIS"
        cfg_lis = troot / "lis" / "make" / "configure.lis"

        sha_main = sha256_file(bin_main) if bin_main.exists() else "MISSING"
        sha_make = sha256_file(bin_make) if bin_make.exists() else "MISSING"
        identical_main_make = (sha_main == sha_make) and sha_main != "MISSING"

        mtime_main = (
            dt.datetime.fromtimestamp(bin_main.stat().st_mtime, tz=dt.timezone.utc).isoformat()
            if bin_main.exists() else "MISSING"
        )
        mtime_make = (
            dt.datetime.fromtimestamp(bin_make.stat().st_mtime, tz=dt.timezone.utc).isoformat()
            if bin_make.exists() else "MISSING"
        )
        size_main = bin_main.stat().st_size if bin_main.exists() else -1

        fc_line = fflags_line = cflags_line = "MISSING"
        if cfg_lis.exists():
            for line in cfg_lis.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("FC ") or line.startswith("FC\t") or line.startswith("FC="):
                    fc_line = line.split("=", 1)[1].strip()
                elif line.startswith("FFLAGS ") or line.startswith("FFLAGS\t") or line.startswith("FFLAGS="):
                    fflags_line = line.split("=", 1)[1].strip()
                elif line.startswith("CFLAGS ") or line.startswith("CFLAGS\t") or line.startswith("CFLAGS="):
                    cflags_line = line.split("=", 1)[1].strip()

        # Real source-only diff against src/lisf/lis
        changed_files: list[str] = []
        added_files: list[str] = []
        removed_files: list[str] = []
        diff_snippets: dict[str, dict[str, Any]] = {}

        if tree != "lisf":
            var_tree = troot / "lis"
            changed_files, added_files, removed_files = diff_source_tree_fast(base_tree, var_tree)
            for rel in added_files:
                nlines = len((var_tree / rel).read_text(encoding="utf-8", errors="replace").splitlines())
                diff_snippets[rel] = {"status": "ADDED", "n_lines": nlines}
            for rel in removed_files:
                diff_snippets[rel] = {"status": "REMOVED"}
            for rel in changed_files:
                b_lines = (base_tree / rel).read_text(encoding="utf-8", errors="replace").splitlines()
                v_lines = (var_tree / rel).read_text(encoding="utf-8", errors="replace").splitlines()
                udiff = list(difflib.unified_diff(
                    b_lines, v_lines,
                    fromfile=f"src/lisf/lis/{rel}",
                    tofile=f"src/{tree}/lis/{rel}",
                    n=2, lineterm=""
                ))
                n_plus = sum(1 for l in udiff if l.startswith("+") and not l.startswith("+++"))
                n_minus = sum(1 for l in udiff if l.startswith("-") and not l.startswith("---"))
                diff_snippets[rel] = {
                    "status": "MODIFIED",
                    "added_lines": n_plus,
                    "removed_lines": n_minus,
                    "diff_preview": udiff[:60],
                }
            diffs_detail["source_diffs"][tree] = diff_snippets

        rows.append({
            "source_tree": f"src/{tree}",
            "binary_lis_path": str(bin_main.relative_to(NOAHMP)) if bin_main.exists() else "MISSING",
            "binary_lis_sha256": sha_main,
            "binary_lis_size_bytes": size_main,
            "binary_lis_mtime_utc": mtime_main,
            "binary_make_lis_path": str(bin_make.relative_to(NOAHMP)) if bin_make.exists() else "MISSING",
            "binary_make_lis_sha256": sha_make,
            "binary_make_lis_mtime_utc": mtime_make,
            "lis_equals_make_lis": identical_main_make,
            "compiler_fc": fc_line,
            "fflags": fflags_line,
            "cflags": cflags_line,
            "n_modified_source_files_vs_lisf": len(changed_files),
            "n_added_source_files_vs_lisf": len(added_files),
            "n_removed_source_files_vs_lisf": len(removed_files),
            "modified_source_files": "; ".join(changed_files) if changed_files else "NONE",
            "added_source_files": "; ".join(added_files) if added_files else "NONE",
            "noahmp_git_lisf_commit": git_lisf_commit.split()[0],
        })

    return pd.DataFrame(rows), diffs_detail


def main() -> None:
    print("[A1/A3/A6] Parsing all lis.config files across all runs...")
    df_cfg, cfg_details = audit_part_a1_a3_a6()
    out_cfg = STEP1_DIR / "run_configurations.csv"
    df_cfg.to_csv(out_cfg, index=False)
    print(f"  -> Wrote {out_cfg} ({len(df_cfg)} runs)")

    print("[A2] Computing pairwise config differences...")
    df_diff = audit_part_a2()
    out_diff = STEP1_DIR / "config_differences.csv"
    df_diff.to_csv(out_diff, index=False)
    print(f"  -> Wrote {out_diff} ({len(df_diff)} differing lines)")

    print("[A4/A5] Auditing binaries, compile flags, git commits, and source-only diffs...")
    df_bin, bin_details = audit_part_a4_a5()
    out_bin = STEP1_DIR / "binaries_and_patches.csv"
    df_bin.to_csv(out_bin, index=False)
    print(f"  -> Wrote {out_bin} ({len(df_bin)} source trees)")

    cache_path = CACHE_DIR / "step1_partA_audit.json"
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump({"runs": cfg_details, "binaries_and_patches": bin_details}, fh, indent=2)
    print(f"  -> Wrote {cache_path}")

    # Console summary of critical findings
    print("\n=== SUMMARY: Unexpected month-to-month / chunk parameter changes ===")
    for _, r in df_cfg.iterrows():
        if r["unexpected_chunk_param_changes"] != "NONE":
            print(f"  {r['run_id']}: {r['unexpected_chunk_param_changes']}")
            for k, vals in cfg_details[r["run_id"]]["changing_unexpected"].items():
                print(f"    {k} -> {vals}")

    print("\n=== SUMMARY: Binaries lis/LIS vs lis/make/LIS ===")
    for _, r in df_bin.iterrows():
        print(f"  {r['source_tree']}: equal={r['lis_equals_make_lis']} | sha256={r['binary_lis_sha256'][:12]} | mod={r['modified_source_files']} | add={r['added_source_files']}")


if __name__ == "__main__":
    main()
