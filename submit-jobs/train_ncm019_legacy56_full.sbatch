#!/bin/bash -l
#SBATCH --job-name=ncm019_legacy_full
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --exclude=htc-g010
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
LOCAL_XSUM="${TMPDIR:-/tmp}/ncm019_xsum_${SLURM_JOB_ID}"
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT/scripts:$PROJECT"
export TOKENIZERS_PARALLELISM=false WANDB_PROJECT=Principled_BrainNCM
cd "$PROJECT"
"$PYTHON" scripts/validate_experiment.py --manifest experiment-manifests/NCM-019.json --launcher submit-jobs/train_ncm019_legacy56_full.sbatch
echo "staging XSum NCM checkpoints to node-local storage" >&2
mkdir -p "$LOCAL_XSUM"
cp -a artifacts/xsum/config.yaml artifacts/xsum/generator.pt artifacts/xsum/tokenizer.pt artifacts/xsum/gpt2 "$LOCAL_XSUM/"
"$PYTHON" scripts/train_legacy_full_ncm_pipeline.py \
  --manifest experiment-manifests/NCM-019.json \
  --predicted-pack artifacts/NCM-017/predicted_ada_matched.npz \
  --xsum-dir "$LOCAL_XSUM" --output-dir artifacts/NCM-019 \
  --mode full --epochs 30 --batch-size 8 --eval-batch-size 16 \
  --bridge-lr 3e-4 --ncm-lr 1e-5 --vqvae-lr 1e-6 \
  --reconstruction-weight 1 --vq-weight 1 --condition-dropout 0.1 --seed 82
"$PYTHON" scripts/finalize_artifacts.py --run-dir artifacts/NCM-019 --manifest experiment-manifests/NCM-019.json
