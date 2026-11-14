#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH=$PWD
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$python_bin" scripts/score_coarse_followup_coverage.py
"$python_bin" scripts/score_coarse_followup_comparison.py
exec "$python_bin" scripts/publish_coarse_followup_metrics.py
