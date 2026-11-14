#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive,short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=NCM141_train_probe
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$python_bin" scripts/validate_training_collapse_probe.py --manifest experiment-manifests/NCM-141.json
exec "$python_bin" scripts/audit_full_training_collapse.py --manifest experiment-manifests/NCM-141.json
