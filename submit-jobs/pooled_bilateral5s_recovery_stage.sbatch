#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
id=${NCM_POOLED_BILATERAL_RECOVERY_ID:?missing run ID}
case "$id" in NCM-084|NCM-085|NCM-086|NCM-087) ;; *) echo "unregistered ID: $id" >&2; exit 2;; esac
manifest=experiment-manifests/$id.json
"$python_bin" scripts/train_pooled_bilateral5s_recovery_stages.py --manifest "$manifest" --preflight-only
"$python_bin" scripts/train_pooled_bilateral5s_recovery_stages.py --manifest "$manifest"
if [[ "$id" == NCM-085 || "$id" == NCM-086 ]]; then
  [[ -e "artifacts/$id/PASSED_FITTED.json" ]] || { echo 'Completed negative fitted gate; dependent stages stop'; exit 4; }
fi
