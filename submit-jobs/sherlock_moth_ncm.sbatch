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
: "${NCM_MOTH_ID:?NCM_MOTH_ID is required}"
root=/data/engs-pnpl/glandau
project=$root/BrainNCM
python_bin=$root/conda/envs/meg2sem/bin/python
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONPATH=$project:$project/vendor/ncm:$root/MEG2SEM/MEG2SEM:$root/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
manifest="experiment-manifests/${NCM_MOTH_ID}.json"
output="$project/artifacts/${NCM_MOTH_ID}"
"$python_bin" scripts/validate_sherlock_moth_ncm.py --manifest "$manifest"
resume_args=()
if [[ -e "$output/resume.pt" ]]; then resume_args+=(--resume); fi
segment_args=()
if [[ -n "${NCM_MOTH_END_UPDATE:-}" ]]; then segment_args+=(--segment-end-update "$NCM_MOTH_END_UPDATE"); fi
exec "$python_bin" scripts/train_sherlock_moth_ncm_60k.py \
  --manifest "$manifest" \
  --assets-dir "$root/elf-cache/pbd001_simple_sentence_meg2sem_20261018" \
  --moth-assets "$root/elf-cache/clean_sherlock_moth_meg2sem_20261007" \
  --stage0-dir "$project/artifacts/NCM-108" --xsum-dir "$project/artifacts/xsum" \
  --meg2sem-root "$root/MEG2SEM/MEG2SEM" --elf-scripts "$root/BrainDiffusion/ELF/scripts" \
  --output-dir "$output" "${segment_args[@]}" "${resume_args[@]}"
