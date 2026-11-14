#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --account=engs-pnpl
#SBATCH --qos=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONPATH=$PWD
python_bin=/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python
"$python_bin" - <<'PY'
from pathlib import Path
import json
required=[Path(f'artifacts/NCM-{n}/update_060000/validation400.json') for n in [174,175]]
marker=Path('artifacts/coarse_branch_night_v1/COMPLETED.json')
complete=json.loads(marker.read_text()) if marker.exists() else {}
valid=(complete.get('status')=='COMPLETED_HISTORICAL_DIAGNOSTIC' and complete.get('update')==60000
       and complete.get('all_six_conditions') and complete.get('all_400_rows') and complete.get('train_only_replay_passed')
       and not complete.get('final_test_opened',True))
if not valid or not all(p.is_file() for p in required):
    out=Path('artifacts/NCM-176');out.mkdir(exist_ok=True)
    (out/'BLOCKED_UPSTREAM.json').write_text(json.dumps({'status':'UPSTREAM_INCOMPLETE_NO_SCORING','missing':[str(p) for p in required if not p.exists()],'final_test_opened':False},indent=2)+'\n')
    raise SystemExit('Paired proposal experiment incomplete; preserve failure and do not score partial output')
PY
exec "$python_bin" scripts/score_frozen_contender_tournament.py --manifest experiment-manifests/NCM-176.json
