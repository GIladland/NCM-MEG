#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --account=engs-asr
#SBATCH --qos=standard
#SBATCH --partition=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --job-name=final-varsity-66k-cfg
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
umask 077
project=/data/engs-asr/jesu4761/BrainNCM
work="$project/runs/final_varsity_66k_late_ramp_training"
cd "$project/runs/final_varsity_66k_late_ramp_runtime"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/vendor/ncm:$project/../IB2T/vendor"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_DIR="$work" WANDB_CACHE_DIR="$work/wandb-cache" WANDB_INIT_TIMEOUT=600 WANDB_MODE=online
exec "$project/.venv-arc-20261221/bin/python" "$project/scripts/archive_66k_late_ramp_epoch_weights_20261222.py" "$1" --work "$work" "${@:2}"
