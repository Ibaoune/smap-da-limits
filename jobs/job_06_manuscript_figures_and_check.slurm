#!/bin/bash
# ==============================================================================
# SLURM Job 06: Increment reconciliation, all 13 manuscript figures, and check
#
# Description:
#     Executes scripts 25 and 29 (written-vs-applied increment and WaPOR
#     reconciliation), scripts 30 through 42 (all 9 main figures and 4
#     supplementary figures), and 99_reproducibility_check.py.
# Inputs:
#     configs/paths.yaml, NOAHMP_ROOT, and outputs from Jobs 01-05.
# Outputs:
#     results/increments_and_spread/, results/interannual/,
#     results/main_figures/, results/supplementary_figures/,
#     results/caches/reproducibility_check_summary.json.
# Usage:
#     sbatch jobs/job_06_manuscript_figures_and_check.slurm
# Dependencies:
#     Conda environment postproc_env; Jobs 01-05 outputs.
# Provenance:
#     Adapted from the NoahMP_Morocco simulation repository
#     (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
# Author:
#     M. El Aabaribaoune (@um6p)
# Created: 2026-12-12    Last modified: 2026-12-12
# ==============================================================================
#SBATCH --job-name=smapda_06_figs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/job_06_manuscript_figures_and_check_%j.out
#SBATCH --error=logs/job_06_manuscript_figures_and_check_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs results
PY="${EVAL_PYTHON:-$HOME/.conda/envs/postproc_env/bin/python}"

"$PY" scripts/25_written_vs_applied_increments_budget.py
"$PY" scripts/29_interannual_increments_and_wapor_reconciliation.py
"$PY" scripts/30_fig02_wilting_qc_rejection_fraction.py
"$PY" scripts/31_fig03_wilting_qc_selection_bias.py
"$PY" scripts/32_fig04_spring_drydown_smap_vs_model.py
"$PY" scripts/33_fig05_monthly_da_minus_ol_changes.py
"$PY" scripts/34_fig06_wilting_filter_ablation_2018.py
"$PY" scripts/35_fig07_water_balance_and_perturbation_mechanisms.py
"$PY" scripts/36_fig08_et_evaluation_gleam_and_wapor.py
"$PY" scripts/37_fig09_streamflow_response_hymap2_2018.py
"$PY" scripts/38_fig10_production_vs_corrected_system_2018.py
"$PY" scripts/39_figS01_bouregreg_baseflow_and_routing_invariance.py
"$PY" scripts/40_figS02_highfreq_applied_vs_archived_increments.py
"$PY" scripts/41_figS03_normalized_innovations_and_spread.py
"$PY" scripts/42_figS04_lalla_chafia_innovations_and_baseflow.py
"$PY" scripts/99_reproducibility_check.py
