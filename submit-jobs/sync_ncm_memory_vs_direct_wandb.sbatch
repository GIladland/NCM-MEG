#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
manifest=experiment-manifests/NCM-076.json
"$python_bin" scripts/sync_ncm_memory_vs_direct_wandb.py --manifest "$manifest" --preflight-only
"$python_bin" scripts/sync_ncm_memory_vs_direct_wandb.py --manifest "$manifest"
