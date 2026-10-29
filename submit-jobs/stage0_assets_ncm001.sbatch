#!/bin/bash -l
#SBATCH --job-name=ncm001_assets
#SBATCH --nodes=1
#SBATCH --clusters=htc
#SBATCH --partition=devel
#SBATCH --qos=priority
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:10:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err

set -euo pipefail

PROJECT=/data/engs-pnpl/glandau/BrainNCM
PYTHON=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
SOURCE=/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018
PREDICTED=/data/engs-pnpl/glandau/elf-cache/pbd051_pbd038_held_predictions_20261024/predicted_ada_matched.npz
PBD038='/data/engs-pnpl/glandau/elf-runs/pbd038_pbd033_cosine3_20261023/run_9155498/checkpoints/content/PBD-038 | PBD033 cosine weight 3 | short Sherlock-epoch=24-epoch_content_set_ndcg_margin_worst_control=-0.0628.ckpt'
OUTPUT="$PROJECT/artifacts/NCM-001"

cd "$PROJECT"
mkdir -p python_deps artifacts submit-jobs
export PYTHONPATH="$PROJECT/python_deps:$PROJECT/vendor/ncm:$PROJECT"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="/tmp/brainncm_hf_${SLURM_JOB_ID:-manual}"

"$PYTHON" scripts/run_stage0.py \
  --project-root "$PROJECT" \
  --source-dir "$SOURCE" \
  --predicted-pack "$PREDICTED" \
  --pbd038-checkpoint "$PBD038" \
  --output-dir "$OUTPUT"
