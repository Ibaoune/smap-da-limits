#!/bin/bash
# ==============================================================================
# SLURM Job 03: Streamflow, upstream catchments, DA budget, and spread diagnostics
#
# Description:
#     Executes scripts 12, 13, 14a, 14, 14b, 15, 09, 16, and 17 to compute 2018 routed
#     streamflow diagnostics, catchment water balances, March 2018 DA mechanism
#     budget, high-frequency applied-vs-archived increments, and ensemble spread.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT, and script-05 water balance outputs.
# Outputs:
#     results/streamflow_and_catchments/, results/water_balance/,
#     and results/increments_and_spread/.
# Usage:
#     sbatch jobs/job_03_streamflow_and_increments.slurm
# Dependencies:
#     Conda environment postproc_env; Job 02 outputs.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================
#SBATCH --job-name=smapda_03_q_incr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=logs/job_03_streamflow_and_increments_%j.out
#SBATCH --error=logs/job_03_streamflow_and_increments_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" scripts/12_streamflow_and_upstream_diagnostics_2018.py
"$PY" scripts/13_streamflow_metrics_and_nic_2018.py
"$PY" scripts/14a_upstream_catchments_base_water_balance_2018.py
"$PY" scripts/14_upstream_catchments_water_balance_2018.py
"$PY" scripts/14b_upstream_catchments_annual_summary_2018.py
"$PY" scripts/15_upstream_catchments_innovations_and_increments.py
"$PY" scripts/09_mechanism_budget_assimilation_march2018.py
"$PY" scripts/16_highfreq_applied_vs_archived_increments.py
"$PY" scripts/17_normalized_innovations_and_ensemble_spread.py
