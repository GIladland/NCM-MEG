#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$project:$project/scripts:${PYTHONPATH:-}
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/skip_completed_segment_retry.py
