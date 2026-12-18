#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --nodelist=htc-g011
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
/usr/bin/python3 - <<'PY'
import datetime, importlib.util, json, os, pathlib, subprocess
root = pathlib.Path.cwd()
spec = importlib.util.spec_from_file_location('new_dual_semantic_campaign', root / 'scripts/ada8_t5seq12_temp16_campaign_20261205.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)
out = campaign.OUT
out.mkdir(exist_ok=True)
check = subprocess.run(['/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python', '-m', 'unittest',
                        'discover', '-s', 'tests', '-p', 'test_ada8_t5seq12_temp16*20261205.py'],
                       capture_output=True, text=True, cwd=root)
record = {'status': 'PASSED' if check.returncode == 0 else 'FAILED_WORKER_TESTS',
          'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'job_id': os.environ['SLURM_JOB_ID'], 'stdout': check.stdout, 'stderr': check.stderr,
          'returncode': check.returncode, 'optimizer_updates': 0, 'protected_opened': False,
          'source_sha256': {p: campaign.sha(root / p) for p in campaign.FILES}}
campaign.write_new(out / ('preflight.json' if check.returncode == 0 else 'preflight_failed_' + os.environ['SLURM_JOB_ID'] + '.json'), record)
print(json.dumps(record), flush=True)
if check.returncode:
    raise SystemExit(check.returncode)
subprocess.run(['/usr/bin/python3', 'scripts/ada8_t5seq12_temp16_campaign_20261205.py', 'register'], check=True, cwd=root)
PY
