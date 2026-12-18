#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
exec /usr/bin/python3 scripts/varsity_campaign_20261205.py watch
