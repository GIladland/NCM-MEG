#!/usr/bin/env bash
#SBATCH --job-name=NCM-051_raw_epoch
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=submit-jobs/train_ncm051_raw_meg_60k_per_epoch-%j.out
#SBATCH --error=submit-jobs/train_ncm051_raw_meg_60k_per_epoch-%j.err
set -euo pipefail
root=/data/engs-pnpl/glandau; project=$root/BrainNCM; cd "$project"
export PYTHONPATH=$project:$project/vendor/ncm:$root/MEG2SEM/MEG2SEM:$root/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
python_bin=$root/conda/envs/meg2sem/bin/python
segment_end="${NCM_SEGMENT_END_UPDATE:-60000}"
"$python_bin" scripts/validate_raw_meg_ncm_60k_per_epoch.py --manifest experiment-manifests/NCM-051.json
if [[ -e "$project/artifacts/NCM-051/result.json" ]]; then
  echo "NCM-051 already complete"; exit 0
fi
resume_args=()
if [[ -e "$project/artifacts/NCM-051/resume.pt" ]]; then resume_args+=(--resume); fi
exec "$python_bin" scripts/train_raw_meg_ncm_60k_per_epoch.py --manifest experiment-manifests/NCM-051.json \
 --assets-dir "$root/elf-cache/pbd001_simple_sentence_meg2sem_20261018" --stage0-dir "$project/artifacts/NCM-046" \
 --xsum-dir "$project/artifacts/xsum" --meg2sem-root "$root/MEG2SEM/MEG2SEM" --elf-scripts "$root/BrainDiffusion/ELF/scripts" \
 --output-dir "$project/artifacts/NCM-051" --segment-end-update "$segment_end" "${resume_args[@]}"
