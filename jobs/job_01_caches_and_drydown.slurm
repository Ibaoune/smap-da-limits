#!/bin/bash
# ==============================================================================
# SLURM Job 01: Monthly pixel cache, uncensored drydown extraction, and QC bias
#
# Description:
#     Executes scripts 01 through 04 to build the 2016-2020 monthly pixel cache,
#     uncensored SMAP drydown and censorship caches, QC selection bias summary,
#     and 2018 experiment metadata/observation counts.
# Inputs:
#     configs/paths.yaml and read-only simulation archives in NOAHMP_ROOT.
# Outputs:
#     results/caches/ and results/drydown_and_qc/.
# Usage:
#     sbatch jobs/job_01_caches_and_drydown.slurm
# Dependencies:
#     Conda environment postproc_env; scripts 01..04.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================
#SBATCH --job-name=smapda_01_drydown
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/job_01_caches_and_drydown_%j.out
#SBATCH --error=logs/job_01_caches_and_drydown_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" scripts/01_build_monthly_pixel_dataset.py
"$PY" scripts/02_extract_smap_drydown_and_censorship.py
"$PY" scripts/03_qc_wilting_selection_bias.py
"$PY" scripts/04_experiment_definitions_and_obs_counts.py
