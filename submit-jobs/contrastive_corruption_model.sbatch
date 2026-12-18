#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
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
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm
export HF_HOME=$project/artifacts/huggingface-cache XDG_CACHE_HOME=$project/artifacts/runtime-cache
export WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
py=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$py" -m unittest tests.test_contrastive_code_corruption tests.test_conditioning_code_corruption tests.test_loss_dynamics_v2
exec "$py" scripts/train_contrastive_code_corruption.py --manifest "${PNT_MANIFEST:?}" --end-update "${PNT_END:?}"
