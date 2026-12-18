#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --job-name=PNT_66k_e36_shortspan
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/evaluate_66k_e36_shortspan_20261216.py
