#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --job-name=PNT_register_and_start
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm
py=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$py" -m unittest discover -s tests -p test_principled_runtime.py
"$py" -m unittest discover -s tests -p test_principled_selection.py
"$py" -m unittest discover -s tests -p test_principled_identity.py
"$py" -m unittest discover -s tests -p test_principled_controls.py
"$py" scripts/register_principled_models.py
for family in O768 O3072 DIRECT T5O768; do
  "$py" scripts/route_principled.py --family "$family"
done
