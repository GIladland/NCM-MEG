#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python -m unittest discover -s tests -p test_t5_scaling_execution_20261207.py -v
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/t5_scaling_campaign_20261207.py register
