#!/bin/bash
# ==============================================================================
# SLURM Job 02: Domain water balance, March 2018 perturbation tests, and ET eval
#
# Description:
#     Executes scripts 05, 06, 07, 08, 10, and 11 for 2017/2018 domain water
#     balances, March 2018 perturbation ablation/mechanism budgets, and 2018
#     evapotranspiration evaluation against GLEAM and WaPOR.
# Inputs:
#     configs/paths.yaml and read-only simulation archives in NOAHMP_ROOT.
# Outputs:
#     results/water_balance/ and results/et_and_vegetation/.
# Usage:
#     sbatch jobs/job_02_water_balance_and_fluxes.slurm
# Dependencies:
#     Conda environment postproc_env; scripts 05..08, 10..11.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================
#SBATCH --job-name=smapda_02_wb_et
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/job_02_water_balance_and_fluxes_%j.out
#SBATCH --error=logs/job_02_water_balance_and_fluxes_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" scripts/05_water_balance_2018.py
"$PY" scripts/06_water_balance_2017_comparison.py
"$PY" scripts/07_perturbation_bias_correction_test_march2018.py
"$PY" scripts/08_mechanism_budget_ensemble_march2018.py
"$PY" scripts/10_et_evaluation_by_texture_2018.py
"$PY" scripts/11_et_evaluation_gleam_wapor_2018.py
