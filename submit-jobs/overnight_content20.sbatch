#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
project=/data/engs-pnpl/glandau/BrainNCM
cd "$project"
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM:/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
id=${NCM_OVERNIGHT_ID:?missing experiment identity}
manifest=experiment-manifests/$id.json
"$python_bin" scripts/train_overnight_content20.py --manifest "$manifest" --preflight-only
args=(--manifest "$manifest")
if [[ -n "${NCM_OVERNIGHT_END_EPOCH:-}" ]]; then
  args+=(--segment-end-epoch "$NCM_OVERNIGHT_END_EPOCH")
fi
"$python_bin" scripts/train_overnight_content20.py "${args[@]}"
if [[ "$id" != NCM-099 && "$id" != NCM-103 && "$id" != NCM-107 && "$id" != NCM-096 && "$id" != NCM-100 && "$id" != NCM-104 ]]; then
  [[ -f "artifacts/$id/PASSED_FITTED.json" ]] || exit 4
fi
