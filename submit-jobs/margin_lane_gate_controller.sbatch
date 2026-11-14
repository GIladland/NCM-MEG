#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/margin_lane_gate_controller.py --phase "${NCM_MARGIN_CONTROLLER_PHASE:?missing phase}"
