#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive,short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux"
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
manifest=experiment-manifests/${NCM_DATASET_ID:?missing experiment ID}.json
output=$project/artifacts/$NCM_DATASET_ID
"$python_bin" scripts/validate_dataset_indicator.py --manifest "$manifest"
"$python_bin" scripts/check_dataset_indicator_cpu.py
resume_args=()
if [[ -e "$output/resume.pt" ]]; then resume_args+=(--resume); fi
segment_args=()
if [[ -n "${NCM_DATASET_END_UPDATE:-}" ]]; then segment_args+=(--segment-end-update "$NCM_DATASET_END_UPDATE"); fi
exec "$python_bin" scripts/train_dataset_indicator.py --manifest "$manifest" \
 --assets-dir /data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018 \
 --moth-assets /data/engs-pnpl/glandau/elf-cache/clean_sherlock_moth_meg2sem_20261007 \
 --stage0-dir "$project/artifacts/NCM-108" --xsum-dir "$project/artifacts/xsum" \
 --meg2sem-root /data/engs-pnpl/glandau/MEG2SEM/MEG2SEM \
 --elf-scripts /data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts \
 --output-dir "$output" "${resume_args[@]}" "${segment_args[@]}"
