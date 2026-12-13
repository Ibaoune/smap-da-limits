#!/bin/bash
# ==============================================================================
# SLURM Job 04: Process closure diagnostics (Part 1: vegetation, runoff, precip)
#
# Description:
#     Executes scripts 18 through 22 covering vegetation/ET partitioning,
#     soil-to-streamflow diagnostics, catchment peak timing, and 2001-2014
#     precipitation forcing evaluation against local ABH gauges.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT, and outputs from Jobs 01-03.
# Outputs:
#     results/et_and_vegetation/, results/streamflow_and_catchments/,
#     results/precipitation_forcing/, results/supplementary_figures/.
# Usage:
#     sbatch jobs/job_04_process_diagnostics_part1.slurm
# Dependencies:
#     Conda environment postproc_env; Jobs 01-03 outputs.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================
#SBATCH --job-name=smapda_04_diag1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/job_04_process_diagnostics_part1_%j.out
#SBATCH --error=logs/job_04_process_diagnostics_part1_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" scripts/18_vegetation_and_et_partitioning.py
"$PY" scripts/19_vegetation_control_and_layer_diagnostics.py
"$PY" scripts/20_soil_to_streamflow_diagnostics.py
"$PY" scripts/21_catchment_water_balance_and_peak_timing.py
"$PY" scripts/22_precipitation_forcing_evaluation.py
