#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_sku:L40S|gpu_sku:A100|gpu_sku:H100
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export NCM_SEGMENT_END_UPDATE=22000
/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/validate_ncm055_short_prefix.py
bash submit-jobs/train_ncm055_raw_meg_60k_dual_held.sbatch
