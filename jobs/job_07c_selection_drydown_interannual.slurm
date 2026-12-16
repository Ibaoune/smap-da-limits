#!/bin/bash
# ==============================================================================
# SLURM Job 07c: Selection Effect, Seasonal Drydown, and Dry/Wet Years Tables
#
# Description:
#     Executes scripts/45_build_selection_drydown_interannual_tables.py after
#     Jobs 07a and 07b to produce manuscript/data/{selection_effect.csv,
#     drydown_by_texture_season.csv, dry_wet_years.csv}.
# Inputs:
#     configs/paths.yaml; caches and outputs from scripts 02, 43, and 44.
# Outputs:
#     manuscript/data/selection_effect.csv;
#     manuscript/data/drydown_by_texture_season.csv;
#     manuscript/data/dry_wet_years.csv.
# Usage:
#     sbatch --dependency=afterok:<job43>:<job44> jobs/job_07c_selection_drydown_interannual.slurm
# Dependencies:
#     Conda environment postproc_env; Jobs 07a and 07b.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-16    Last modified: 2026-12-16
# ==============================================================================
#SBATCH --job-name=smapda_45_tbls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/job_07c_selection_drydown_interannual_%j.out
#SBATCH --error=logs/job_07c_selection_drydown_interannual_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs manuscript/data
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" -u scripts/45_build_selection_drydown_interannual_tables.py
