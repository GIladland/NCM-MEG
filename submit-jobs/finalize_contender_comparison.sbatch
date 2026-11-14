#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD WANDB_CACHE_DIR=$PWD/.wandb-cache
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/finalize_contender_comparison.py --result "${NCM_COMPARISON_RESULT:?missing frozen result}" --publish-wandb
