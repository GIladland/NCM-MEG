#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive,short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
retry=()
if [[ -n "${NCM_CLEAN_DIRECT_PREVIOUS_ATTEMPT:-}" ]]; then
  retry+=(--previous-attempt "$NCM_CLEAN_DIRECT_PREVIOUS_ATTEMPT")
fi
exec "$python_bin" scripts/dispatch_clean_direct.py \
  --experiment "${NCM_CLEAN_DIRECT_ID:?missing ID}" \
  --end-update "${NCM_CLEAN_DIRECT_END:?missing endpoint}" "${retry[@]}"
