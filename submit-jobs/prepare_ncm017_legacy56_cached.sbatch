#!/bin/bash -l
#SBATCH --job-name=ncm017_legacy56_pack
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
ROOT=/data/engs-pnpl/glandau
PROJECT=$ROOT/BrainNCM
PYTHON=$ROOT/conda/envs/meg2sem/bin/python
SOURCE=$ROOT/MEG2SEM/MEG2SEM/utils/models_evaluation/models_outputs/56xy56zr_ep152
export PYTHONPATH="$PROJECT/scripts:$PROJECT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export WANDB_PROJECT=Principled_BrainNCM
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-017.json --launcher submit-jobs/prepare_ncm017_legacy56_cached.sbatch
"$PYTHON" scripts/prepare_legacy56_cached_pack.py \
  --source-dir "$SOURCE" \
  --tokenizer-dir "$PROJECT/artifacts/xsum/gpt2" \
  --output-dir "$PROJECT/artifacts/NCM-017" \
  --validation-fraction 0.20 --split-seed 82
