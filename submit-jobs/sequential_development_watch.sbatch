#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --job-name=NAD_sequential_watch
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --constraint="cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/watch_sequential_development.py
