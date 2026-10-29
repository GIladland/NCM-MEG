#!/bin/bash -l
#SBATCH --job-name=ncm006_diag
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err

set -euo pipefail

PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
MANIFEST="$PROJECT/experiment-manifests/NCM-006.json"
LAUNCHER="$PROJECT/submit-jobs/diagnose_ncm006.sbatch"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=Principled_BrainNCM

cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest "$MANIFEST" --launcher "$LAUNCHER"
"$PYTHON" scripts/diagnose_ncm005.py \
  --manifest "$MANIFEST" \
  --predicted-pack /data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz \
  --exact-ada /data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018/embeddings_ada.npy \
  --xsum-dir "$PROJECT/artifacts/xsum" \
  --ncm005-dir "$PROJECT/artifacts/NCM-005" \
  --output-dir "$PROJECT/artifacts/NCM-006" \
  --batch-size 32 \
  --train-generation-rows 128 \
  --seed 82
