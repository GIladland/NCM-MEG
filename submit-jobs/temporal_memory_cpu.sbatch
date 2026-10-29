#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONPATH=$PWD:$PWD/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
manifest=experiment-manifests/${NCM_TEMPORAL_ID:?missing run ID}.json
"$python_bin" scripts/train_temporal_memory_pilot.py --manifest "$manifest" --preflight-only
if [[ "$NCM_TEMPORAL_ID" == NCM-060 ]]; then
 "$python_bin" scripts/prepare_temporal_memory_pilot.py --manifest "$manifest"
elif [[ "$NCM_TEMPORAL_ID" == NCM-068 ]]; then
 "$python_bin" scripts/compare_temporal_memory_pilots.py --manifest "$manifest"
else
 exit 2
fi
