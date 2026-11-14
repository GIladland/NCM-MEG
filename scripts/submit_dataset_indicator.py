#!/usr/bin/env python3
"""Submit both registered dataset arms held; release only in a second invocation."""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path
from validate_dataset_indicator import validate
from validate_sherlock_moth_ncm import sha256

ROOT=Path(__file__).resolve().parents[1]
RECEIPT=ROOT/'campaign-status/sherlock_moth_indicator_v1/jobs.json'

def run(args):
    return subprocess.run(args,check=True,text=True,capture_output=True).stdout.strip()

def main():
    p=argparse.ArgumentParser();p.add_argument('--release',action='store_true');a=p.parse_args()
    if a.release:
        receipt=json.loads(RECEIPT.read_text())
        if receipt['released']:raise ValueError('already released')
        if not receipt['submission_complete']:raise ValueError('partial submission cannot be released')
        for eid,digest in receipt['manifests'].items():
            if sha256(ROOT/f'experiment-manifests/{eid}.json')!=digest:raise ValueError('registration changed')
        # The historical replacement targets are resolved exactly and must
        # still be pending with zero elapsed time before any cancellation.
        for job in receipt['superseded_unstarted_jobs']:
            record=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
            if 'JobState=PENDING' not in record or 'RunTime=00:00:00' not in record:
                raise ValueError(f'old job is no longer unstarted: {job}')
        run(['scancel','--clusters=htc',','.join(map(str,receipt['superseded_unstarted_jobs']))])
        receipt['superseded_jobs_canceled']=True
        RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        run(['scontrol','--clusters=htc','release',','.join(str(r['job_id']) for r in receipt['jobs'])])
        receipt['released']=True
        RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        print(json.dumps(receipt,indent=2));return
    if RECEIPT.exists():raise FileExistsError('refusing duplicate dataset job submission')
    cache={}
    import validate_sherlock_moth_ncm as baseline_module
    import validate_dataset_indicator as new_module
    def cached_sha(path):
        path=Path(path);stat=path.stat();key=(str(path),stat.st_size,stat.st_mtime_ns)
        if key not in cache:cache[key]=sha256(path)
        return cache[key]
    baseline_module.sha256=cached_sha;new_module.sha256=cached_sha
    manifests={n:validate(ROOT/f'experiment-manifests/NCM-{n:03d}.json',pending=True) for n in range(113,121)}
    old_jobs=[r['job_id'] for r in json.loads((ROOT/'campaign-status/raw_meg_sherlock_moth_60k_v1/jobs.json').read_text())['jobs'] if r['experiment_id']!='NCM-108']
    for number in range(109,113):
        if (ROOT/f'artifacts/NCM-{number:03d}').exists():
            raise ValueError('old MOTH arm has artifacts; operational replacement requires zero updates')
    for job in old_jobs:
        record=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
        if 'JobState=PENDING' not in record or 'RunTime=00:00:00' not in record:raise ValueError('old MOTH job started')
    jobs=[]
    for first,pace,key in [(113,9209426,'interleaved'),(117,9209412,'indicator')]:
        dependency=f'afterany:{pace}'
        for offset in range(4):
            number=first+offset; endpoints=list(range(5000,60001,5000)) if offset==3 else [None]
            for endpoint in endpoints:
                duration=['00:30:00','03:00:00','06:00:00','03:30:00'][offset]
                job=int(run(['sbatch','--clusters=htc','--hold','--parsable',f'--dependency={dependency}',
                    f'--time={duration}',f'--job-name=NCM{number}_{key}_{endpoint or manifests[number]["wandb"]["phase"]}',
                    f'--export=ALL,NCM_DATASET_ID=NCM-{number:03d},NCM_DATASET_END_UPDATE={endpoint or ""}',
                    'submit-jobs/dataset_indicator.sbatch']).split(';')[0])
                jobs.append({'job_id':job,'experiment_id':f'NCM-{number:03d}','arm':key,
                    'stage':manifests[number]['wandb']['phase'],'target_update':endpoint,'dependency':dependency})
                dependency=f'afterok:{job}'
                # Persist each held submission, including partial submissions.
                receipt={'campaign':'sherlock_moth_indicator_v1','qos':'standard',
                    'jobs':jobs,'released':False,'submission_complete':False,
                    'superseded_unstarted_jobs':old_jobs,'superseded_jobs_canceled':False,
                    'manifests':{f'NCM-{n:03d}':sha256(ROOT/f'experiment-manifests/NCM-{n:03d}.json') for n in manifests},
                    'wandb_runs':{key:manifests[first]['wandb']['run_id'] for first,key in [(113,'interleaved'),(117,'indicator')]}}
                RECEIPT.parent.mkdir(parents=True,exist_ok=True)
                RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    receipt['submission_complete']=True
    RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
