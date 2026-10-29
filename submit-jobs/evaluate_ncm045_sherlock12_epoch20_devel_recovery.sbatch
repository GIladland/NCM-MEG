#!/bin/bash -l
#SBATCH --job-name=NCM-045_s12_e20_r1
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=devel
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export WANDB_MODE=offline OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
"$PYTHON" scripts/validate_legacy56_sherlock12_epoch20.py --manifest experiment-manifests/NCM-045.json --launcher "$0"
"$PYTHON" scripts/evaluate_legacy56_sherlock12_epoch20.py --manifest experiment-manifests/NCM-045.json --xsum-dir artifacts/xsum
