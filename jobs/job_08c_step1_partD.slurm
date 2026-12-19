#!/bin/bash
# ==============================================================================
# SLURM Job 08c: Step 1 Part D — Mech_diag State Audit & Standalone GMAO Replay
#
# Description:
#     Executes scripts/52_audit_applied_perturbations.py on a compute node to:
#       - D2: Parse all 32 MPI mech_diag.*.txt logs across 7 March 2018 runs
#       - D3: Run and bit-for-bit validate standalone Fortran GMAO replay on
#             35 cells (5 per texture) for March and July 2018 (forcing & state)
#       - D4: Reproduce full LIS_metforcingMod.F90 forcing chain, verify daily
#             TotalPrecip_tavg, and quantify the k=1 indexing bug.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT (read-only), replay_gmao_driver binary.
# Outputs:
#     manuscript/data/step1/applied_vs_generated_perturbations.csv;
#     results/caches/step1_partD_audit.json.
# Usage:
#     sbatch jobs/job_08c_step1_partD.slurm
# Dependencies:
#     Conda environment postproc_env, GCC 13.3.0 compiled replay_gmao_driver.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-19    Last modified: 2026-12-19
# ==============================================================================
#SBATCH --job-name=smapda_s1_D
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/job_08c_step1_D_%j.out
#SBATCH --error=logs/job_08c_step1_D_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results/caches manuscript/data/step1
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" -u scripts/52_audit_applied_perturbations.py
