#!/bin/bash -l
#SBATCH --job-name=ncm004_resume
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err

set -euo pipefail

PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
MANIFEST="$PROJECT/experiment-manifests/NCM-004.json"
LAUNCHER="$PROJECT/submit-jobs/resume_ncm004_capacity32.sbatch"
RUN_DIR="$PROJECT/artifacts/NCM-004"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=Principled_BrainNCM

cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest "$MANIFEST" --launcher "$LAUNCHER"
if [[ -f "$RUN_DIR/result.json" ]]; then
  echo "NCM-004 already has a completed scientific result; no resume needed."
  exit 0
fi
"$PYTHON" scripts/train_capacity.py \
  --manifest "$MANIFEST" \
  --predicted-pack /data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz \
  --stage0-dir "$PROJECT/artifacts/NCM-001" \
  --xsum-dir "$PROJECT/artifacts/xsum" \
  --output-dir "$RUN_DIR" \
  --stage 2b \
  --updates 10000 \
  --resume
