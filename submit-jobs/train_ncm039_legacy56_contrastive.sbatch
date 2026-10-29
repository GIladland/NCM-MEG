#!/bin/bash -l
#SBATCH --job-name=NCM-039_contrastive
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
LOCAL_XSUM="${TMPDIR:-/tmp}/NCM-039_xsum_${SLURM_JOB_ID}"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-039.json --launcher "$0"
"$PYTHON" scripts/validate_legacy56_contrastive.py --manifest experiment-manifests/NCM-039.json --launcher "$0"
mkdir -p "$LOCAL_XSUM"
cp -a artifacts/xsum/config.yaml artifacts/xsum/generator.pt artifacts/xsum/tokenizer.pt artifacts/xsum/gpt2 "$LOCAL_XSUM/"
RESUME_ARGS=()
if [[ -e artifacts/NCM-039/resume.pt && ! -e artifacts/NCM-039/result.json ]]; then
    RESUME_ARGS+=(--resume)
fi
"$PYTHON" scripts/train_legacy56_contrastive.py --manifest experiment-manifests/NCM-039.json --xsum-dir "$LOCAL_XSUM" "${RESUME_ARGS[@]}"
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-039 --manifest experiment-manifests/NCM-039.json
if [[ 0 -lt 3 && -f artifacts/NCM-039/PASSED.json ]]; then
    "$PYTHON" scripts/queue_legacy56_contrastive.py --project-root "$PROJECT" --inventory "/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-020-inventory-v2" --stage-index $((0 + 1))
fi
