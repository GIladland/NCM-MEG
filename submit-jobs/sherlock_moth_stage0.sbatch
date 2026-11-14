#!/usr/bin/env bash
#SBATCH --job-name=NCM108_moth_audit
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=submit-jobs/NCM108_moth_audit-%j.out
#SBATCH --error=submit-jobs/NCM108_moth_audit-%j.err
set -euo pipefail
root=/data/engs-pnpl/glandau
project=$root/BrainNCM
python_bin=$root/conda/envs/meg2sem/bin/python
cd "$project"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$project:$project/vendor/ncm:${PYTHONPATH:-}
"$python_bin" scripts/validate_sherlock_moth_ncm.py --manifest experiment-manifests/NCM-108.json
exec "$python_bin" scripts/prepare_sherlock_moth_ncm.py \
  --manifest experiment-manifests/NCM-108.json \
  --sherlock-assets "$root/elf-cache/pbd001_simple_sentence_meg2sem_20261018" \
  --sherlock-selection "$project/artifacts/NCM-046" \
  --moth-assets "$root/elf-cache/clean_sherlock_moth_meg2sem_20261007" \
  --xsum-dir "$project/artifacts/xsum" --output-dir "$project/artifacts/NCM-108"
