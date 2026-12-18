#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:29:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/t5_scaling_campaign_20261207.py watch
