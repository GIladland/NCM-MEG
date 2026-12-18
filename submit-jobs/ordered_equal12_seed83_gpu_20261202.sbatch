#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
export HF_HOME=$PWD/artifacts/huggingface-cache XDG_CACHE_HOME=$PWD/artifacts/runtime-cache WANDB_DIR=$PWD/wandb WANDB_CACHE_DIR=$PWD/.wandb-cache
if [[ ${ORDERED_EQUAL12_SEED83_ACTION:?} == proof ]]; then
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
fi
exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python -c 'import ordered_equal12_seed83_20261202 as c; exec(compile(c.worker_source(), str(c.ROOT / "scripts/run_direct_equal12_20261201.py"), "exec"), {"__name__": "__main__", "__file__": str(c.ROOT / "scripts/run_direct_equal12_20261201.py")})'
