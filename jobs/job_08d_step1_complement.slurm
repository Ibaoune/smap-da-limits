#!/bin/bash
#SBATCH --job-name=smapda_s1_comp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/step1_comp_%j.out
#SBATCH --error=logs/step1_comp_%j.err
# Author: M. El Aabaribaoune (@um6p)

set -euo pipefail

cd /home/mohammad.elaabaribao/lustre/empowermed-ahl6xm8o7mg/users/mohammad.elaabaribao/studies/smap-da-limits
mkdir -p logs

export PYTHONPATH=src
$HOME/.conda/envs/postproc_env/bin/python -B scripts/54_audit_lag_frequency_and_schedule.py
