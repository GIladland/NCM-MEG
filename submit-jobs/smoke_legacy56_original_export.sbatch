#!/bin/bash -l
#SBATCH --job-name=ncm_legacy56_orig_smoke
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
ROOT=/data/engs-pnpl/glandau
PROJECT=$ROOT/BrainNCM
MEG2SEM=$ROOT/MEG2SEM/MEG2SEM
PYTHON=$ROOT/conda/envs/meg2sem/bin/python
CHECKPOINT="$MEG2SEM/wandb/56xy56zr/checkpoints/ctrl_nohard_seed49-epoch=152-val_loss=15.24.ckpt"
LOCAL_CHECKPOINT="${TMPDIR:-/tmp}/56xy56zr_epoch152_${SLURM_JOB_ID}.ckpt"
OUTPUT="$PROJECT/artifacts/NCM-017-original-smoke-${SLURM_JOB_ID}"
export PYTHONPATH="$MEG2SEM:$PROJECT/scripts:$PROJECT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$PROJECT"
echo "staging checkpoint to node-local storage" >&2
cp "$CHECKPOINT" "$LOCAL_CHECKPOINT"
"$PYTHON" scripts/export_legacy56_original_corpus.py \
  --meg2sem-root "$MEG2SEM" \
  --libribrain-root "$ROOT/MEG2SEM/LibriBrain" \
  --checkpoint "$LOCAL_CHECKPOINT" \
  --tokenizer-dir "$PROJECT/artifacts/xsum/gpt2" \
  --output-dir "$OUTPUT" \
  --batch-size 4 --smoke-rows-per-split 4 --device cuda
