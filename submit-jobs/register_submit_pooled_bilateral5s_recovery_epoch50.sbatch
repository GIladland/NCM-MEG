#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
"$python_bin" scripts/register_pooled_bilateral5s_recovery_epoch50.py
manifest=experiment-manifests/NCM-088.json
"$python_bin" scripts/train_pooled_bilateral5s_recovery_epoch50.py --manifest "$manifest" --preflight-only
"$python_bin" scripts/submit_pooled_bilateral5s_recovery_epoch50.py --manifest "$manifest" --controller-job "$SLURM_JOB_ID"
