#!/bin/bash
# ==============================================================================
# SLURM Job 07d: Generate All Seven Publication Manuscript Figures (PDF & PNG)
#
# Description:
#     Executes scripts/46_generate_manuscript_figures.py to generate
#     manuscript/figures/fig01.{pdf,png} through fig07.{pdf,png} at 300 dpi.
# Inputs:
#     manuscript/data/*.csv; results/caches/*.{npz,csv};
#     results/drydown_and_qc/tau_vs_clay_slopes_bootstrap.csv.
# Outputs:
#     manuscript/figures/fig01.{pdf,png} .. fig07.{pdf,png}.
# Usage:
#     sbatch jobs/job_07d_manuscript_figures.slurm
# Dependencies:
#     Conda environment postproc_env; Jobs 07a, 07b, 07c.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-16    Last modified: 2026-12-16
# ==============================================================================
#SBATCH --job-name=smapda_46_figs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/job_07d_manuscript_figures_%j.out
#SBATCH --error=logs/job_07d_manuscript_figures_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs manuscript/figures
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" -u scripts/46_generate_manuscript_figures.py
