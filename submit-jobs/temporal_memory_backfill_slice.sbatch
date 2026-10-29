#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --signal=B:USR1@90
#SBATCH --requeue
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
id=${NCM_TEMPORAL_ID:?missing run ID}
manifest=experiment-manifests/$id.json
artifact_root=artifacts/$id
child=''
requeue_window() {
  trap - USR1 TERM
  if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  if [[ -e "$artifact_root/result.json" ]]; then
    return
  fi
  echo "Requeueing $id from its last atomic checkpoint" >&2
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue_window USR1 TERM
"$python_bin" scripts/train_temporal_memory_pilot.py --manifest "$manifest" --preflight-only
if [[ -e "$artifact_root/result.json" ]]; then
  status=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$artifact_root/result.json")
  [[ "$status" == PASSED_FITTED ]] && exit 0
  echo 'Completed negative fitted gate; dependent arm stops' >&2
  exit 4
fi
"$python_bin" scripts/train_temporal_memory_pilot.py --manifest "$manifest" &
child=$!
wait "$child"
child=''
[[ -e "$artifact_root/PASSED_FITTED.json" ]] || { echo 'Completed negative fitted gate; dependent arm stops' >&2; exit 4; }
