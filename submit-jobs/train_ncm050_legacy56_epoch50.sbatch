#!/bin/bash -l
#SBATCH --job-name=NCM-050_epoch50
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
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
LOCAL_XSUM="${TMPDIR:-/tmp}/NCM-050_xsum_${SLURM_JOB_ID}"
LOCAL_PARENT="${TMPDIR:-/tmp}/NCM-050_parent_${SLURM_JOB_ID}.pt"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
# Dedicated preflight retains scripts/validate_experiment.py and the immutable
# epoch-50 continuation policy.
"$PYTHON" scripts/validate_legacy56_epoch50.py --manifest experiment-manifests/NCM-050.json --launcher "$0"
SEGMENT_END="${NCM_SEGMENT_END_EPOCH:-50}"
if [[ -e artifacts/NCM-050/result.json ]]; then
    echo "NCM-050 already complete"; exit 0
fi
mkdir -p "$LOCAL_XSUM"
cp -a artifacts/xsum/config.yaml artifacts/xsum/generator.pt artifacts/xsum/tokenizer.pt artifacts/xsum/gpt2 "$LOCAL_XSUM/"
RESUME_ARGS=()
if [[ -e artifacts/NCM-050/resume.pt && ! -e artifacts/NCM-050/result.json ]]; then
    RESUME_ARGS+=(--resume)
else
    cp artifacts/NCM-034/resume.pt "$LOCAL_PARENT"
    RESUME_ARGS+=(--parent-checkpoint "$LOCAL_PARENT")
fi
"$PYTHON" scripts/train_legacy56_epoch50.py --manifest experiment-manifests/NCM-050.json --xsum-dir "$LOCAL_XSUM" \
    --segment-end-epoch "$SEGMENT_END" "${RESUME_ARGS[@]}"
if [[ -e artifacts/NCM-050/result.json ]]; then
    "$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-050 --manifest experiment-manifests/NCM-050.json
fi
