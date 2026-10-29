#!/bin/bash -l
#SBATCH --job-name=NCM-045_s12_e20_r3
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export WANDB_MODE=offline OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export NCM_SEALED_PREFLIGHT_MANIFEST_SHA256=4c1a8bb1cff72a64630f0d9f80802e3721824513e44a8e347cba9829d47ecaf9
cd "$PROJECT"
ACTUAL_MANIFEST_SHA256=$(sha256sum experiment-manifests/NCM-045.json | cut -d' ' -f1)
test "$ACTUAL_MANIFEST_SHA256" = "$NCM_SEALED_PREFLIGHT_MANIFEST_SHA256"
"$PYTHON" scripts/evaluate_legacy56_sherlock12_epoch20.py --manifest experiment-manifests/NCM-045.json --xsum-dir artifacts/xsum
