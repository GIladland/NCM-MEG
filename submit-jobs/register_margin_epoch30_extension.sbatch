#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONPATH=/data/engs-pnpl/glandau/BrainNCM/scripts:/data/engs-pnpl/glandau/BrainNCM:${PYTHONPATH:-}
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/register_margin_epoch30_extension.py

