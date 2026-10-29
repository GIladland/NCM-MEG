#!/bin/bash -l
#SBATCH --job-name=NCM-036_direct_t5
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/elf-cache/conda-envs/braindiffusion-elf-torch271cu118/bin/python
LOCAL_T5="${TMPDIR:-/tmp}/NCM-036_t5_${SLURM_JOB_ID}"
export PYTHONPATH="$PROJECT:$PROJECT/scripts"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=Principled_BrainNCM HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-036.json --launcher "$0"
"$PYTHON" scripts/validate_legacy56_t5.py --manifest experiment-manifests/NCM-036.json --launcher "$0"
mkdir -p "$LOCAL_T5"
cp -a artifacts/t5-small/. "$LOCAL_T5/"
RESUME_ARGS=()
if [[ -e artifacts/NCM-036/resume.pt && ! -e artifacts/NCM-036/result.json ]]; then
    RESUME_ARGS+=(--resume)
fi
"$PYTHON" scripts/train_legacy56_t5.py --manifest experiment-manifests/NCM-036.json --t5-dir "$LOCAL_T5" "${RESUME_ARGS[@]}"
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-036 --manifest experiment-manifests/NCM-036.json
if [[ 1 -lt 3 && -f artifacts/NCM-036/PASSED.json ]]; then
    "$PYTHON" scripts/queue_legacy56_t5.py --project-root "$PROJECT" --inventory "/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-020-inventory-v2" --stage-index $((1 + 1))
fi
