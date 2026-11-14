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
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/audit_speculative_moth_gate.py \
  --experiment-id "${NCM_SPEC_GATE_ID:?missing experiment ID}" \
  --gate-kind "${NCM_SPEC_GATE_KIND:?missing gate kind}" \
  --full-chain "${NCM_SPEC_FULL_CHAIN:?missing full chain}"
