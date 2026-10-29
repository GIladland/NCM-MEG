#!/bin/bash -l
#SBATCH --job-name=NCM-034_32k_epoch20
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive,short,medium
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
LOCAL_XSUM="${TMPDIR:-/tmp}/NCM-034_xsum_${SLURM_JOB_ID}"
LOCAL_PARENT="${TMPDIR:-/tmp}/NCM-034_parent_${SLURM_JOB_ID}.pt"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
# Dedicated preflight retains scripts/validate_experiment.py and the immutable epoch-one policy.
"$PYTHON" scripts/validate_legacy56_epoch20.py --manifest experiment-manifests/NCM-034.json --launcher "$0"
mkdir -p "$LOCAL_XSUM"
cp -a artifacts/xsum/config.yaml artifacts/xsum/generator.pt artifacts/xsum/tokenizer.pt artifacts/xsum/gpt2 "$LOCAL_XSUM/"
RESUME_ARGS=()
if [[ -e artifacts/NCM-034/resume.pt && ! -e artifacts/NCM-034/result.json ]]; then
    RESUME_ARGS+=(--resume)
else
    cp artifacts/NCM-033/resume.pt "$LOCAL_PARENT"
    RESUME_ARGS+=(--parent-checkpoint "$LOCAL_PARENT")
fi
"$PYTHON" scripts/train_legacy56_epoch20.py --manifest experiment-manifests/NCM-034.json --xsum-dir "$LOCAL_XSUM" "${RESUME_ARGS[@]}"
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-034 --manifest experiment-manifests/NCM-034.json
