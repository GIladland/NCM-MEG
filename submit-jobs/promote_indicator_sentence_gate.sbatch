#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONPATH=$PWD:$PWD/scripts:${PYTHONPATH:-}
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/promote_indicator_sentence_gate.py \
  --experiment-id "${NCM_SENTENCE_GATE_ID:?missing experiment ID}" \
  --matched-minimum "${NCM_SENTENCE_GATE_MATCHED_MIN:?missing matched threshold}" \
  --permutation-margin-minimum "${NCM_SENTENCE_GATE_MARGIN_MIN:?missing margin threshold}" \
  --downstream-job "${NCM_SENTENCE_GATE_DOWNSTREAM:?missing downstream job}"
