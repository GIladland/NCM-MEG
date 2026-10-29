#!/bin/bash -l
#SBATCH --job-name=ncm020_legacy56_export
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
MEG2SEM=/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM
CHECKPOINT="$MEG2SEM/wandb/56xy56zr/checkpoints/ctrl_nohard_seed49-epoch=152-val_loss=15.24.ckpt"
LOCAL_CHECKPOINT="${TMPDIR:-/tmp}/ncm020_epoch152_${SLURM_JOB_ID}.ckpt"
export PYTHONPATH="$PROJECT/python_deps:$MEG2SEM:$PROJECT/scripts:$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-020.json --launcher submit-jobs/export_ncm020_legacy56.sbatch
cp "$CHECKPOINT" "$LOCAL_CHECKPOINT"
"$PYTHON" scripts/export_legacy56_training.py --manifest experiment-manifests/NCM-020.json --checkpoint "$LOCAL_CHECKPOINT" --meg2sem-root "$MEG2SEM"
"$PYTHON" scripts/queue_legacy56_campaign.py --project-root "$PROJECT" --inventory "$PROJECT/artifacts/NCM-020-inventory-v2" --all-arms
