#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint="gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
export HF_HOME=$PWD/artifacts/huggingface-cache XDG_CACHE_HOME=$PWD/artifacts/runtime-cache WANDB_DIR=$PWD/wandb WANDB_CACHE_DIR=$PWD/.wandb-cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/t5_scaling_33k_admission_20261207.py worker
