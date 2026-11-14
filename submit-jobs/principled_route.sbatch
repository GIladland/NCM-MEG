#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/route_principled.py --family "${PNT_FAMILY:?}" --finished-job "${PNT_FINISHED:?}"
