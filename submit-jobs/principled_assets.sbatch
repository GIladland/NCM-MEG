#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --constraint=cpu&os:redhat9&os_version:9.4&os_flavour:AlmaLinux
#SBATCH --job-name=NCM261_principled_assets
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export HF_HOME=$project/artifacts/huggingface-cache
export XDG_CACHE_HOME=$project/artifacts/runtime-cache
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm
py=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$py" -m unittest discover -s tests -p test_principled_assets.py
exec "$py" scripts/prepare_principled_assets.py
