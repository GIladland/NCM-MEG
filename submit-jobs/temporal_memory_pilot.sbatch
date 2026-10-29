#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
id=${NCM_TEMPORAL_ID:?missing run ID}
manifest=experiment-manifests/$id.json
"$python_bin" scripts/train_temporal_memory_pilot.py --manifest "$manifest" --preflight-only
if [[ "$id" == NCM-060 ]]; then
  "$python_bin" scripts/prepare_temporal_memory_pilot.py --manifest "$manifest"
elif [[ "$id" == NCM-068 ]]; then
  "$python_bin" scripts/compare_temporal_memory_pilots.py --manifest "$manifest"
else
  "$python_bin" scripts/train_temporal_memory_pilot.py --manifest "$manifest"
  if [[ "$id" == NCM-062 || "$id" == NCM-063 || "$id" == NCM-065 || "$id" == NCM-066 ]]; then
    [[ -e "artifacts/$id/PASSED_FITTED.json" ]] || { echo 'Completed negative fitted gate; dependent arm stops'; exit 4; }
  fi
fi
