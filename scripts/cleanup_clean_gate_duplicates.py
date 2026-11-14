#!/usr/bin/env python3
"""Remove only redundant last.pt exports, retaining each complete clean gate resume."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from cleanup_completed_capacity_weights import strings,signature
from submit_joint_lexical import save,run
from supervise_registered_overnight import checkpoint_cursor
from validate_clean_direct import sha
OUT=ROOT/'campaign-status/clean_contenders_20261107/storage_cleanup'


def inventory():
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    protected=set()
    for p in (ROOT/'experiment-manifests').glob('NCM-*.json'):
        for value in strings(json.loads(p.read_text())):
            if value.startswith(str(ROOT/'artifacts')+'/') and Path(value).suffix in {'.pt','.pth','.ckpt','.safetensors'}:protected.add(Path(value))
    protected_inodes={p.stat().st_ino for p in protected if p.exists()}
    rows=[]
    for n in [189,190,193,194,197,198,201,202]:
        eid=f'NCM-{n}';folder=ROOT/'artifacts'/eid;last=folder/'last.pt';resume=folder/'resume.pt'
        if not last.exists():continue
        if any(eid.replace('-','') in line.split('|')[1] for line in queue.splitlines()):raise ValueError('Gate still queued: '+eid)
        result=json.loads((folder/'result.json').read_text());manifest=ROOT/f'experiment-manifests/{eid}.json';digest=sha(manifest)
        if result['status'] not in {'SMOKE_PASSED','PASSED_FITTED'} or result['manifest_sha256']!=digest:raise ValueError('Gate incomplete or wrong lineage')
        cursor=checkpoint_cursor(resume,digest,result['updates_completed'],'updates')
        if cursor['update']!=result['updates_completed']:raise ValueError('Retained state is not complete')
        if last.is_symlink() or last in protected or last.stat().st_ino in protected_inodes:raise ValueError('Export is a protected fitted parent')
        rows.append({'experiment_id':eid,'delete':str(last),'signature':signature(last),'export_sha256':sha(last),
            'retained_resume':str(resume),'retained_resume_sha256':sha(resume),'retained_cursor':cursor,
            'result_sha256':sha(folder/'result.json'),'manifest_sha256':digest,
            'reason':'Redundant last export; complete same-endpoint resume, released matching VQ, all scores/controls and gate markers retained.'})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();plan=OUT/'plan.json'
    if not a.apply:
        if plan.exists():raise FileExistsError('Existing cleanup plan')
        rows=inventory();save(plan,{'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'authorization':'Existing user instruction clean all checkpoints other than baselines, documented in harness and checkpoint_cleanup_20261104/plan.json; narrow this operation to redundant clean fitted-gate last.pt exports.',
            'source_sha256':sha(__file__),'files':rows,'delete_bytes':sum(r['signature']['bytes'] for r in rows),
            'all_complete_resume_states_retained':True,'all_nonweight_artifacts_retained':True,'free_bytes_before':shutil.disk_usage(ROOT).free})
        print(json.dumps({'status':'PLANNED','exports':len(rows),'GiB':sum(r['signature']['bytes'] for r in rows)/1024**3}));return
    receipt=OUT/'receipt.json'
    if receipt.exists():raise FileExistsError('Cleanup already attempted')
    reg=json.loads(plan.read_text())
    if reg['source_sha256']!=sha(__file__) or reg['files']!=inventory():raise ValueError('Cleanup operands changed')
    reg['deleted']=[];save(receipt,reg)
    for row in reg['files']:
        path=Path(row['delete'])
        if signature(path)!=row['signature'] or sha(row['retained_resume'])!=row['retained_resume_sha256']:raise ValueError('Checkpoint changed')
        path.unlink();reg['deleted'].append(str(path));save(receipt,reg)
    reg['free_bytes_after']=shutil.disk_usage(ROOT).free;reg['applied']=True;save(receipt,reg)
    print(json.dumps({'status':'APPLIED','exports':len(reg['deleted']),'GiB_freed':reg['delete_bytes']/1024**3,
        'free_GiB':reg['free_bytes_after']/1024**3,'all_complete_resume_states_retained':True}))


if __name__=='__main__':main()
