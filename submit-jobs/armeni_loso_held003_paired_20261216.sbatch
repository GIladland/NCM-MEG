#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:29:00
#SBATCH --no-requeue
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
export CUDA_VISIBLE_DEVICES=
export CUBLAS_WORKSPACE_CONFIG=:4096:8 WANDB_INIT_TIMEOUT=600
export HF_HOME=$PWD/artifacts/huggingface-cache XDG_CACHE_HOME=$PWD/artifacts/runtime-cache
export WANDB_DIR=$PWD/wandb WANDB_CACHE_DIR=$PWD/.wandb-cache
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/evaluate_armeni_loso_paired_20261216.py "$@"
