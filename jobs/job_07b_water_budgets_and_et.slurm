#!/bin/bash
# ==============================================================================
# SLURM Job 07b: 2016-2020 & 2018 Domain Water Budgets and ET Evaluation
#
# Description:
#     Executes scripts/44_build_water_budgets_and_et.py to generate
#     manuscript/data/{water_budget_2016_2020.csv, water_budget_2018_domain.csv,
#     et_evaluation.csv} and domain/ET caches for Figures 1 and 7.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT (read-only).
# Outputs:
#     manuscript/data/water_budget_2016_2020.csv;
#     manuscript/data/water_budget_2018_domain.csv;
#     manuscript/data/et_evaluation.csv;
#     results/caches/domain_climatology_2016_2020.npz;
#     results/caches/et_monthly_series_2016_2020.csv;
#     results/caches/water_budget_2016_2020_monthly.csv.
# Usage:
#     sbatch jobs/job_07b_water_budgets_and_et.slurm
# Dependencies:
#     Conda environment postproc_env.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-16    Last modified: 2026-12-16
# ==============================================================================
#SBATCH --job-name=smapda_44_wbet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/job_07b_water_budgets_and_et_%j.out
#SBATCH --error=logs/job_07b_water_budgets_and_et_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results/caches manuscript/data
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" -u scripts/44_build_water_budgets_and_et.py
