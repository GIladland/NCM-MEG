#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --job-name=NCM125_comparison_view_recovery
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 GOMAXPROCS=2 GOMEMLIMIT=256MiB
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_DISABLE_CODE=true WANDB_DIR=$PWD/wandb
/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/recover_baseline_reference_20261030.py
.report-venv/bin/python scripts/publish_moth_baseline_comparison.py
