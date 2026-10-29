#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
experiment_id=${NCM_TEMPORAL_PREFIX_ID:?missing experiment ID}
manifest=experiment-manifests/$experiment_id.json
python_args=(--manifest "$manifest")
if [[ "$experiment_id" == "NCM-094" ]]; then
  python_args+=(--segment-end-epoch "${NCM_TEMPORAL_PREFIX_SEGMENT_END:?missing segment endpoint}")
fi
"$python_bin" scripts/train_temporal_prefix.py "${python_args[@]}" --preflight-only
"$python_bin" scripts/train_temporal_prefix.py "${python_args[@]}"
if [[ "$experiment_id" == "NCM-092" || "$experiment_id" == "NCM-093" ]]; then
  [[ -e "artifacts/$experiment_id/PASSED_FITTED.json" ]] || { echo 'Completed negative fitted gate; dependent chain stops'; exit 4; }
fi
