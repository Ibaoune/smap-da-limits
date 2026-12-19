#!/bin/bash
# ==============================================================================
# SLURM Job 08a: Step 1 Parts A & B — Configurations, Binaries & Initial States
#
# Description:
#     Executes scripts/49_audit_run_configurations.py and
#     scripts/50_audit_initial_states.py on a compute node to avoid heavy
#     Lustre metadata/NetCDF reads on the login node.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT (read-only).
# Outputs:
#     manuscript/data/step1/{run_configurations,config_differences,
#     binaries_and_patches,initial_states_by_member,initial_state_differences}.csv;
#     results/caches/step1_part{A,B}_audit.json.
# Usage:
#     sbatch jobs/job_08a_step1_configs_and_ic.slurm
# Dependencies:
#     Conda environment postproc_env, GNU diff, tar + zstd.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-19    Last modified: 2026-12-19
# ==============================================================================
#SBATCH --job-name=smapda_s1_AB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/job_08a_step1_AB_%j.out
#SBATCH --error=logs/job_08a_step1_AB_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results/caches manuscript/data/step1
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

echo "=== Running Part A: scripts/49_audit_run_configurations.py ==="
"$PY" -u scripts/49_audit_run_configurations.py

echo "=== Running Part B: scripts/50_audit_initial_states.py ==="
"$PY" -u scripts/50_audit_initial_states.py
