#!/bin/bash -l
#SBATCH --job-name=NCM-033_32k_one_epoch
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive,short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
LOCAL_XSUM="${TMPDIR:-/tmp}/NCM-033_xsum_${SLURM_JOB_ID}"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
# Dedicated preflight extends scripts/validate_experiment.py, retaining its hashes and test lock.
"$PYTHON" scripts/validate_legacy56_one_epoch.py --manifest experiment-manifests/NCM-033.json --launcher "$0"
mkdir -p "$LOCAL_XSUM"
cp -a artifacts/xsum/config.yaml artifacts/xsum/generator.pt artifacts/xsum/tokenizer.pt artifacts/xsum/gpt2 "$LOCAL_XSUM/"
RESUME_ARGS=()
if [[ -e artifacts/NCM-033/resume.pt && ! -e artifacts/NCM-033/result.json ]]; then
    RESUME_ARGS+=(--resume)
fi
"$PYTHON" scripts/train_legacy56_one_epoch.py --manifest experiment-manifests/NCM-033.json --xsum-dir "$LOCAL_XSUM" "${RESUME_ARGS[@]}"
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-033 --manifest experiment-manifests/NCM-033.json
