#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_sku:RTX8000&gpu_mem:48GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=NCM103_endpoint_completion
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/complete_prefix20_endpoint.py --seal campaign-status/overnight_20261102/prefix20_completion_seal.json
