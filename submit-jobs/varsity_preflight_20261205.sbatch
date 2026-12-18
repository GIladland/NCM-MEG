#!/usr/bin/env bash
#SBATCH --clusters=htc
#SBATCH --partition=short,interactive
#SBATCH --qos=standard
#SBATCH --account=engs-pnpl
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=submit-jobs/%x-%j.out
#SBATCH --error=submit-jobs/%x-%j.err
set -euo pipefail
cd /data/engs-pnpl/glandau/BrainNCM
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTHONPATH=$PWD:$PWD/scripts:$PWD/vendor/ncm
/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python - <<'PY'
import json,os,subprocess
import scripts.varsity_campaign_20261205 as c
c.OUT.mkdir(parents=True,exist_ok=True)
t=subprocess.run(['/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python','-m','unittest','discover','-s','tests','-p','test_varsity_20261205.py'],capture_output=True,text=True)
c.write_new(c.OUT/'preflight.json',{'status':'PASSED' if t.returncode==0 else 'FAILED','utc':c.now(),'job_id':os.environ['SLURM_JOB_ID'],'stdout':t.stdout,'stderr':t.stderr,'files':{p:c.sha(c.ROOT/p) for p in c.FILES},'protected_opened':False})
if t.returncode:raise SystemExit(t.returncode)
c.register()
PY
