#!/usr/bin/env bash
#SBATCH --job-name=NCM-046_raw_stage0
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=submit-jobs/prepare_ncm046_raw_meg_stage0-%j.out
#SBATCH --error=submit-jobs/prepare_ncm046_raw_meg_stage0-%j.err
set -euo pipefail
root=/data/engs-pnpl/glandau
project=$root/BrainNCM
cd "$project"
export PYTHONPATH=$project:$project/vendor/ncm:${PYTHONPATH:-}
python_bin=$root/conda/envs/meg2sem/bin/python
"$python_bin" scripts/validate_raw_meg_ncm_60k.py --manifest experiment-manifests/NCM-046.json
exec "$python_bin" scripts/prepare_raw_meg_ncm_60k.py \
 --manifest experiment-manifests/NCM-046.json \
 --assets-dir "$root/elf-cache/pbd001_simple_sentence_meg2sem_20261018" \
 --xsum-dir "$project/artifacts/xsum" --output-dir "$project/artifacts/NCM-046" --seed 82
