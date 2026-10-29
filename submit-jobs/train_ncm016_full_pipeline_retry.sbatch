#!/bin/bash -l
#SBATCH --job-name=ncm016_full_pipe
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-016.json --launcher submit-jobs/train_ncm016_full_pipeline_retry.sbatch
"$PYTHON" scripts/train_full_ncm_pipeline.py --manifest experiment-manifests/NCM-016.json --predicted-pack /data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz --xsum-dir artifacts/xsum --output-dir artifacts/NCM-016 --mode full --epochs 3 --batch-size 8 --eval-batch-size 16 --bridge-lr 3e-4 --ncm-lr 1e-5 --vqvae-lr 1e-6 --reconstruction-weight 1 --vq-weight 1 --condition-dropout 0.1 --seed 82
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-016 --manifest experiment-manifests/NCM-016.json
