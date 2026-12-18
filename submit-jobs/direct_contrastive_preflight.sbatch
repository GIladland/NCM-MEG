#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --job-name=NAD_direct_contrastive_preflight
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --constraint="cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/bootstrap_direct_contrastive.py
