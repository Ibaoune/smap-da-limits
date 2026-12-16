#!/bin/bash
# ==============================================================================
# SLURM Job 07a: Full 2016-2020 SMAP QC & Wilting-Point Rejection Audit
#
# Description:
#     Executes scripts/43_audit_smap_qc_and_rejection.py to audit all LIS SMAP
#     screening stages (read, CDF rescaling, Noah-MP model QC) across 2016-2020
#     for DA-NoCDF and DA-CDF, and export manuscript/data/rejection_by_texture_season.csv.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT (read-only).
# Outputs:
#     manuscript/data/rejection_by_texture_season.csv;
#     results/caches/smap_qc_full_audit_2016_2020.csv;
#     results/caches/smap_am_pm_counts_2016_2020.csv;
#     results/caches/smap_cdf_discrepancy_audit_2016_2020.csv;
#     results/caches/smap_rejection_maps_2016_2020.npz.
# Usage:
#     sbatch jobs/job_07a_smap_qc_audit.slurm
# Dependencies:
#     Conda environment postproc_env.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-16    Last modified: 2026-12-16
# ==============================================================================
#SBATCH --job-name=smapda_43_qc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/job_07a_smap_qc_audit_%j.out
#SBATCH --error=logs/job_07a_smap_qc_audit_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results/caches manuscript/data
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" -u scripts/43_audit_smap_qc_and_rejection.py
