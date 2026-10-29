#!/bin/bash -l
#SBATCH --job-name=ncm012_bridge30
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-012.json --launcher submit-jobs/train_ncm012_bridge30_retry.sbatch
mkdir artifacts/NCM-012
cp artifacts/NCM-005/resume.pt artifacts/NCM-012/resume.pt
cp artifacts/NCM-005/best.pt artifacts/NCM-012/best.pt
cp artifacts/NCM-005/eval_epoch_*.json artifacts/NCM-012/
"$PYTHON" scripts/train_validation_pilot.py --manifest experiment-manifests/NCM-012.json --predicted-pack /data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz --xsum-dir artifacts/xsum --output-dir artifacts/NCM-012 --epochs 30 --batch-size 32 --eval-batch-size 32 --resume
"$PYTHON" scripts/postprocess_bridge30.py --run-dir artifacts/NCM-012
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-012 --manifest experiment-manifests/NCM-012.json
