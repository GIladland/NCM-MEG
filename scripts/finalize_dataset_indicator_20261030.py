#!/usr/bin/env python3
"""Record and release a verified zero-update prelaunch metadata correction."""
import argparse
import json
import subprocess
from pathlib import Path
import validate_dataset_indicator as new_module
import validate_sherlock_moth_ncm as baseline_module
from validate_sherlock_moth_ncm import sha256

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'campaign-status/sherlock_moth_indicator_v1'
def run(args):return subprocess.run(args,check=True,text=True,capture_output=True).stdout.strip()
def main():
    p=argparse.ArgumentParser();p.add_argument('--release',action='store_true');a=p.parse_args()
    receipt=json.loads((DIR/'jobs.json').read_text())
    for row in receipt['jobs']:
        status=run(['scontrol','--clusters=htc','show','job',str(row['job_id']),'-o'])
        if 'JobState=PENDING' not in status or 'RunTime=00:00:00' not in status:
            raise ValueError('all corrected jobs must still have zero runtime')
    if a.release:
        if receipt['released']:raise ValueError('already released')
        for eid,digest in receipt['manifests'].items():
            if sha256(ROOT/f'experiment-manifests/{eid}.json')!=digest:raise ValueError('changed registration')
        run(['scontrol','--clusters=htc','release',','.join(str(r['job_id']) for r in receipt['jobs'])])
        receipt['released']=True
        (DIR/'jobs.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        print(json.dumps({'released':True,'jobs':len(receipt['jobs'])}));return
    for n in range(113,121):
        if (ROOT/f'artifacts/NCM-{n:03d}').exists():raise ValueError('experiment already has artifacts')
    cache={}
    def cached_sha(path):
        path=Path(path);stat=path.stat();key=(str(path),stat.st_size,stat.st_mtime_ns)
        if key not in cache:cache[key]=sha256(path)
        return cache[key]
    new_module.sha256=cached_sha;baseline_module.sha256=cached_sha
    for n in range(113,121):new_module.validate(ROOT/f'experiment-manifests/NCM-{n:03d}.json',pending=True)
    revised={f'NCM-{n:03d}':sha256(ROOT/f'experiment-manifests/NCM-{n:03d}.json') for n in range(113,121)}
    revision={'reason':'Add missing inherited text-overlap audit reporting metadata and enforce it at preflight; no scientific setting changes.',
        'zero_runtime_and_no_artifacts_verified':True,'source_data_parent_preflight':'PASSED_ALL_EIGHT',
        'original_manifests':receipt['manifests'],'revised_manifests':revised,
        'original_manifest_copies':'campaign-status/sherlock_moth_indicator_v1/prelaunch/'}
    (DIR/'prelaunch_revision.json').write_text(json.dumps(revision,indent=2,sort_keys=True)+'\n')
    receipt['manifests']=revised;receipt['released']=False;receipt['prelaunch_revision']='prelaunch_revision.json'
    (DIR/'jobs.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(revision,indent=2))
if __name__=='__main__':main()
