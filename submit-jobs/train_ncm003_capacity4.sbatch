#!/bin/bash -l
#SBATCH --job-name=ncm003_cap4
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err

set -euo pipefail

PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
MANIFEST="$PROJECT/experiment-manifests/NCM-003.json"
LAUNCHER="$PROJECT/submit-jobs/train_ncm003_capacity4.sbatch"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=Principled_BrainNCM

cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest "$MANIFEST" --launcher "$LAUNCHER"
"$PYTHON" scripts/train_capacity.py \
  --manifest "$MANIFEST" \
  --predicted-pack /data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz \
  --stage0-dir "$PROJECT/artifacts/NCM-001" \
  --xsum-dir "$PROJECT/artifacts/xsum" \
  --output-dir "$PROJECT/artifacts/NCM-003" \
  --stage 2a \
  --updates 5000
