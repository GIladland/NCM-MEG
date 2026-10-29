#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_sku:L40S|gpu_sku:A100|gpu_sku:H100
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --signal=B:USR1@90
#SBATCH --requeue
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
marker=artifacts/NCM-055/SEGMENT_022000.json
child=''
requeue_window() {
  trap - USR1 TERM
  if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  if [[ -e "$marker" ]]; then
    return
  fi
  echo 'Requeueing NCM-055 from its last atomic checkpoint' >&2
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_window USR1 TERM
if [[ -e "$marker" ]]; then
  echo 'NCM-055 update22000 already complete'
  exit 0
fi
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$python_bin" scripts/validate_ncm055_backfill_slice.py
export NCM_SEGMENT_END_UPDATE=22000
bash submit-jobs/train_ncm055_raw_meg_60k_dual_held.sbatch &
child=$!
wait "$child"
child=''
[[ -e "$marker" ]]
