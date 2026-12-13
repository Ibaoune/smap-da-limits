#!/bin/bash
# ==============================================================================
# Orchestrator for the full smap-da-limits post-processing workflow on SLURM
#
# Description:
#     Submits the 6 post-processing SLURM jobs covering scripts 01 through 42
#     plus 99_reproducibility_check.py with strict afterok dependency chaining.
#     Writes strictly into results/ and logs/.
# Inputs:
#     SLURM job scripts in jobs/; optional EVAL_PYTHON environment variable.
# Outputs:
#     Complete caches, tables, figures, and reproducibility report in results/.
# Usage:
#     bash jobs/run_full_workflow.sh
# Dependencies:
#     SLURM (sbatch); Conda environment postproc_env.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
mkdir -p logs results

export EVAL_PYTHON="${EVAL_PYTHON:-}"

J1=$(sbatch --parsable --export=ALL jobs/job_01_caches_and_drydown.slurm)
J2=$(sbatch --parsable --export=ALL jobs/job_02_water_balance_and_fluxes.slurm)
J3=$(sbatch --parsable --export=ALL --dependency="afterok:${J2}" jobs/job_03_streamflow_and_increments.slurm)
J4=$(sbatch --parsable --export=ALL --dependency="afterok:${J1}:${J2}:${J3}" jobs/job_04_process_diagnostics_part1.slurm)
J5=$(sbatch --parsable --export=ALL --dependency="afterok:${J1}:${J2}:${J3}" jobs/job_05_process_diagnostics_part2.slurm)
J6=$(sbatch --parsable --export=ALL --dependency="afterok:${J4}:${J5}" jobs/job_06_manuscript_figures_and_check.slurm)

echo "Submitted full smap-da-limits workflow (6 jobs):"
echo "  J1 job_01_caches_and_drydown                 = ${J1}"
echo "  J2 job_02_water_balance_and_fluxes           = ${J2}"
echo "  J3 job_03_streamflow_and_increments          = ${J3} (afterok:${J2})"
echo "  J4 job_04_process_diagnostics_part1          = ${J4} (afterok:${J1}:${J2}:${J3})"
echo "  J5 job_05_process_diagnostics_part2          = ${J5} (afterok:${J1}:${J2}:${J3})"
echo "  J6 job_06_manuscript_figures_and_check       = ${J6} (afterok:${J4}:${J5})"
