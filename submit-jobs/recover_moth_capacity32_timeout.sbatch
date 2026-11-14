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
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/recover_moth_capacity32_timeout.py \
  --experiment-id "${NCM_MOTH_GATE_ID:?missing gate ID}" \
  --predecessor-job "${NCM_MOTH_GATE_JOB:?missing gate job}" \
  --downstream-job "${NCM_MOTH_FULL_JOB:?missing full job}"

