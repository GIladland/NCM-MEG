#!/usr/bin/env python3
"""One bounded exact continuation of the interrupted NCM-103 epoch5 segment."""
import argparse
import json
import subprocess
from pathlib import Path
from overnight_ncm_support import validate, sha

ROOT=Path(__file__).resolve().parents[1]
RECEIPT=ROOT/'campaign-status/sherlock_moth_indicator_v1/context_recovery.json'
EXPECTED='d2733050bbc7e6f3d3dee1ffc862b0370b31906e317f1c919331e85887c57e3a'

def run(args):return subprocess.run(args,check=True,text=True,capture_output=True).stdout.strip()

def main():
    p=argparse.ArgumentParser();p.add_argument('--release',action='store_true');a=p.parse_args()
    if a.release:
        r=json.loads(RECEIPT.read_text())
        if r['released']:raise ValueError('already released')
        if sha(ROOT/'artifacts/NCM-103/resume.pt')!=EXPECTED:raise ValueError('checkpoint changed')
        # Bind the existing next writer before releasing the sole recovery job.
        run(['scontrol','--clusters=htc','update','JobId=9209417',f"Dependency=afterok:{r['job_id']}"])
        r['next_dependency_rebound']=True
        RECEIPT.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
        run(['scontrol','--clusters=htc','release',str(r['job_id'])])
        r['released']=True
        RECEIPT.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
        print(json.dumps(r,indent=2));return
    if RECEIPT.exists():raise FileExistsError('recovery already registered')
    states=run(['sacct','--clusters=htc','-X','-j','9209416','--format=State','-n','-P'])
    if states.strip()!='TIMEOUT':raise ValueError('predecessor was not a verified timeout')
    validate(ROOT/'experiment-manifests/NCM-103.json')
    resume=ROOT/'artifacts/NCM-103/resume.pt'
    if sha(resume)!=EXPECTED:raise ValueError('checkpoint changed')
    if (ROOT/'artifacts/NCM-103/SEGMENT_EPOCH_005.json').exists():raise ValueError('endpoint already complete')
    next_job=run(['scontrol','--clusters=htc','show','job','9209417','-o'])
    if 'JobState=PENDING' not in next_job:raise ValueError('next writer is not pending')
    job=int(run(['sbatch','--clusters=htc','--hold','--parsable',
        '--job-name=NCM103_prefix_exact_e5_recovery',
        f'--export=ALL,NCM_PREFIX_RESUME_SHA256={EXPECTED}',
        'submit-jobs/context_prefix_resume_guard.sbatch']).split(';')[0])
    r={'experiment_id':'NCM-103','reason':'TIMEOUT infrastructure interruption',
       'predecessor_job':9209416,'job_id':job,'next_job':9209417,
       'checkpoint_sha256':EXPECTED,'manifest_sha256':sha(ROOT/'experiment-manifests/NCM-103.json'),
       'scalar_metadata':{'update':7000,'epoch':5,'cursor':10720},
       'endpoint_update':7075,'endpoint_epoch':5,'qos':'standard','time_limit':'01:00:00',
       'same_wandb_identity':True,'new_scientific_budget':False,
       'released':False,'next_dependency_rebound':False}
    RECEIPT.parent.mkdir(parents=True,exist_ok=True)
    RECEIPT.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
