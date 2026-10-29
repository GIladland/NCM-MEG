#!/bin/bash -l
#SBATCH --job-name=ncm005_valpilot
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=medium
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err

set -euo pipefail

PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
MANIFEST="$PROJECT/experiment-manifests/NCM-005.json"
LAUNCHER="$PROJECT/submit-jobs/train_ncm005_validation_pilot.sbatch"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=Principled_BrainNCM

cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest "$MANIFEST" --launcher "$LAUNCHER"
"$PYTHON" scripts/train_validation_pilot.py \
  --manifest "$MANIFEST" \
  --predicted-pack /data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz \
  --xsum-dir "$PROJECT/artifacts/xsum" \
  --output-dir "$PROJECT/artifacts/NCM-005" \
  --epochs 10 \
  --batch-size 32 \
  --eval-batch-size 32
