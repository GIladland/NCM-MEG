#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /data/engs-pnpl/glandau/BrainNCM
out=campaign-status/glance_sherlock8_test_20261218
base=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
test "${SLURM_JOB_ID:?}" != ""
test ! -e "$out/glance_holdout_aggregate.json"
test ! -e "$out/glance_holdout_features_20261223.npz"
test "$(stat -c %d "${TMPDIR:?}")" != "$(stat -c %d .)"
stage=$(mktemp -d "$TMPDIR/glance-sh8.XXXXXXXX")
tar --extract --file=- --directory "$stage" --no-same-owner --no-same-permissions
publisher="$stage/glance_embeddinggemma_57c266a_20261212"
echo "5ae6b75c2e8a3b17b47442fbbdc75a80af51553620efb561450f0196589362ed  $publisher/receipt.json" | sha256sum -c -
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
"$base" -m venv --system-site-packages "$stage/text-env"
python="$stage/text-env/bin/python"
unset PYTHONPATH
"$python" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
"$python" -m pip install --no-cache-dir 'transformers==4.57.6' 'sentence-transformers==5.3.0'
export PYTHONPATH="$PWD:$PWD/scripts:$PWD/vendor/ncm:$PWD/../BrainDiffusion/ELF/scripts"
"$python" scripts/evaluate_glance_sherlock8_test_20261218.py encode \
  --publisher-stage "$publisher" --features "$out/glance_holdout_features_20261223.npz"
"$base" scripts/evaluate_glance_sherlock8_test_20261218.py score \
  --features "$out/glance_holdout_features_20261223.npz"
