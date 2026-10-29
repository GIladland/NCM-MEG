#!/bin/bash -l
#SBATCH --job-name=NCM-043_sherlock12_panel
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
SOURCE=/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM/utils/models_evaluation/models_outputs/56xy56zr_ep152
EVENTS=/data/engs-pnpl/glandau/MEG2SEM/LibriBrain/Sherlock1/derivatives/events
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
cd "$PROJECT"
"$PYTHON" scripts/validate_legacy56_sherlock12.py --manifest experiment-manifests/NCM-043.json --launcher "$0"
"$PYTHON" scripts/prepare_legacy56_sherlock12_panel.py \
  --manifest experiment-manifests/NCM-043.json --source-dir "$SOURCE" --events-dir "$EVENTS" \
  --tokenizer-dir artifacts/xsum/gpt2
