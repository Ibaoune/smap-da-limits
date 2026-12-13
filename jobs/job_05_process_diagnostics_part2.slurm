#!/bin/bash
# ==============================================================================
# SLURM Job 05: Process closure diagnostics (Part 2: hydraulics, screening, 2016-2020)
#
# Description:
#     Executes scripts 23, 24, 26, 27, and 28 covering soil hydraulics and
#     drydown robustness, groundwater dynamics, irrigation/screening flags,
#     increment gap by soil state, and 2016-2020 interannual variability.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT, and outputs from Jobs 01-03.
# Outputs:
#     results/drydown_and_qc/, results/increments_and_spread/,
#     results/interannual/, results/supplementary_figures/.
# Usage:
#     sbatch jobs/job_05_process_diagnostics_part2.slurm
# Dependencies:
#     Conda environment postproc_env; Jobs 01-03 outputs.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================
#SBATCH --job-name=smapda_05_diag2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=logs/job_05_process_diagnostics_part2_%j.out
#SBATCH --error=logs/job_05_process_diagnostics_part2_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" scripts/23_soil_hydraulics_drydown_and_groundwater.py
"$PY" scripts/24_drydown_robustness_and_groundwater_budget.py
"$PY" scripts/26_irrigation_and_observation_screening.py
"$PY" scripts/27_soil_state_increment_gap_and_screening.py
"$PY" scripts/28_interannual_variability_2016_2020.py
