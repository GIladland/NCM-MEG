#!/bin/bash -l
#SBATCH --job-name=ncm018_legacy_smoke
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-018.json --launcher submit-jobs/train_ncm018_legacy56_full_smoke.sbatch
"$PYTHON" scripts/train_legacy_full_ncm_pipeline.py \
  --manifest experiment-manifests/NCM-018.json \
  --predicted-pack artifacts/NCM-017/predicted_ada_matched.npz \
  --xsum-dir artifacts/xsum --output-dir artifacts/NCM-018 \
  --mode smoke --batch-size 4 --eval-batch-size 4 \
  --bridge-lr 3e-4 --ncm-lr 1e-5 --vqvae-lr 1e-6 --seed 82
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-018 --manifest experiment-manifests/NCM-018.json
