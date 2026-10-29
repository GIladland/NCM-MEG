#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
end_epoch=${NCM_POOLED_END_EPOCH:?missing registered segment endpoint}
manifest=experiment-manifests/NCM-088.json
"$python_bin" scripts/train_pooled_bilateral5s_recovery_epoch50.py --manifest "$manifest" --preflight-only --skip-large-parent-hash
"$python_bin" scripts/train_pooled_bilateral5s_recovery_epoch50.py --manifest "$manifest" --segment-end-epoch "$end_epoch" --skip-large-parent-hash
