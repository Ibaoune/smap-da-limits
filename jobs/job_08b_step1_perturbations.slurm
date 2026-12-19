#!/bin/bash
# ==============================================================================
# SLURM Job 08b: Step 1 Part C — Perturbation Pairing & Daily Precip Control
#
# Description:
#     Executes scripts/51_audit_perturbation_sequences.py on a compute node to
#     audit all LIS_DAPERT_*.bin binary states (2016-2020, 2017, 2018) and
#     cross-check cell-by-cell daily TotalPrecip_tavg across all run pairs.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT (read-only).
# Outputs:
#     manuscript/data/step1/perturbation_pairing.csv;
#     results/caches/step1_partC_audit.json.
# Usage:
#     sbatch jobs/job_08b_step1_perturbations.slurm
# Dependencies:
#     Conda environment postproc_env.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-19    Last modified: 2026-12-19
# ==============================================================================
#SBATCH --job-name=smapda_s1_C
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/job_08b_step1_C_%j.out
#SBATCH --error=logs/job_08b_step1_C_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results/caches manuscript/data/step1
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" -u scripts/51_audit_perturbation_sequences.py
