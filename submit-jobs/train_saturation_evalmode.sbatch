#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB
#SBATCH --exclude=htc-g010
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
root=/data/engs-pnpl/glandau
project=$root/BrainNCM
cd "$project"
python_bin=$root/conda/envs/meg2sem/bin/python
export PYTHONPATH=$project:$project/scripts:$project/vendor/ncm:$root/MEG2SEM/MEG2SEM:$root/BrainDiffusion/ELF/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 WANDB_DIR=$project/wandb WANDB_CACHE_DIR=$project/.wandb-cache
id=${NCM_EXTENSION_ID:?missing extension ID}
manifest=experiment-manifests/$id.json
out=$project/artifacts/$id
if [[ -e "$out/result.json" ]]; then exit 0; fi
"$python_bin" scripts/saturation_support_evalmode.py --manifest "$manifest" --prepare
end_epoch=$("$python_bin" - "$out" "$id" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]);id=sys.argv[2]
progress=out/'progress.json'
last=json.loads(progress.read_text())['epoch'] if progress.exists() else json.loads((out/'parent_seal.json').read_text())['last_complete_epoch']
print(min(100,last+(5 if id=='NCM-058' else 4)))
PY
)
if [[ "$id" == NCM-058 ]]; then
  "$python_bin" scripts/train_legacy56_saturation.py --manifest "$manifest" --xsum-dir "$project/artifacts/xsum" --resume --segment-end-epoch "$end_epoch"
elif [[ "$id" == NCM-069 ]]; then
  end_update=$((end_epoch * 1415))
  "$python_bin" scripts/train_raw_meg_ncm_saturation_evalmode.py --manifest "$manifest" \
    --assets-dir "$root/elf-cache/pbd001_simple_sentence_meg2sem_20261018" --stage0-dir "$project/artifacts/NCM-046" \
    --xsum-dir "$project/artifacts/xsum" --meg2sem-root "$root/MEG2SEM/MEG2SEM" --elf-scripts "$root/BrainDiffusion/ELF/scripts" \
    --output-dir "$out" --resume --segment-end-update "$end_update"
else
  echo 'Unregistered extension'; exit 1
fi
if [[ ! -e "$out/result.json" ]]; then
  "$python_bin" scripts/saturation_support_evalmode.py --manifest "$manifest"
  sbatch --parsable --job-name="${id}_saturation" --dependency="afterok:$SLURM_JOB_ID" \
    --export="ALL,NCM_EXTENSION_ID=$id" submit-jobs/train_saturation_evalmode.sbatch
fi
