#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint="gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --job-name=PNT_66k_held_contrib
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
umask 077
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/brainncm-mpl-${SLURM_JOB_ID}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/run_66k_held_contributions_20261215.py "$@"
