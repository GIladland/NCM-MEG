#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=NCMordered_cpu
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm
py=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$py" scripts/check_ordered_prefix.py --output campaign-status/ordered_prefix_20261108/numerical_checks.json
"$py" scripts/register_ordered_prefix.py
"$py" -c 'from validate_ordered_prefix import audit,ROOT; print(audit(ROOT/"experiment-manifests/NCM-230.json",pending=True))'
