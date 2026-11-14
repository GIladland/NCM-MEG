#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_gen:Ampere|gpu_gen:Hopper|gpu_gen:Lovelace&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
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
if [[ -n "${NCM_GUARDED_PREVIOUS:-}" ]]; then retry+=(--previous-attempt "$NCM_GUARDED_PREVIOUS"); fi
exec "$python_bin" scripts/run_clean_direct_guarded.py \
  --manifest "experiment-manifests/${NCM_GUARDED_ID:?missing ID}.json" \
  --end-update "${NCM_GUARDED_END:?missing endpoint}" "${retry[@]}"
