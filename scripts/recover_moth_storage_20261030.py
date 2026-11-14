#!/usr/bin/env python3
"""Register and perform two exact scientific-recipe smoke recoveries."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
DEST = ROOT / 'campaign-status/sherlock_moth_indicator_v1/storage_recovery_20261030.json'

def run(args):
    return subprocess.check_output(args, text=True).strip()

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def job(jid):
    raw = run(['scontrol','--clusters=htc','show','job',str(jid),'-o'])
    return {'raw': raw, **dict(re.findall(r'(\S+?)=(\S+)',raw))}

def main():
    if DEST.exists(): raise FileExistsError('existing recovery; inspect before retrying')
    if shutil.disk_usage(ROOT).free < 10 * 2**30: raise RuntimeError('insufficient storage headroom')
    import validate_dataset_indicator as v
    import validate_sherlock_moth_ncm as b
    cache = {}
    def cached(p):
        p = Path(p); s = p.stat(); key = (str(p),s.st_size,s.st_mtime_ns)
        if key not in cache: cache[key] = sha(p)
        return cache[key]
    v.sha256 = b.sha256 = cached
    for n in range(113,121): v.validate(ROOT / f'experiment-manifests/NCM-{n:03d}.json',pending=True)
    rows = [(113,9211640,9211641),(117,9211655,9211656)]
    r = {'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'authorization':'User requests recovery after checkpoint cleanup, prioritizing both MOTH arms.',
         'failure_class':'INFRASTRUCTURE_FAILED',
         'failure':'Both smoke attempts failed checkpoint reload; filesystem exhaustion confirmed. Corrupt checkpoint bytes were removed under the explicit cleanup authorization.',
         'scientific_change':False,'test_lock_state':'LOCKED_UNAVAILABLE',
         'policy':'Same manifests, seeds, initialization, data, controls, 2-update smoke budget and shared W&B identities. No fitted state promoted. Preserve each failed attempt before fresh deterministic smoke replay.',
         'manifest_sha256':{f'NCM-{n:03d}':sha(ROOT/f'experiment-manifests/NCM-{n:03d}.json') for n in range(113,121)},
         'jobs':[],'released':False,'before':{},'archives':[]}
    for n,old,child in rows:
        account = run(['sacct','--clusters=htc','-j',str(old),'-n','-X','-P','-o','JobIDRaw,State,ExitCode'])
        if not any(line.startswith(f'{old}|FAILED|') for line in account.splitlines()): raise RuntimeError(account)
        root = ROOT/f'artifacts/NCM-{n:03d}'
        if (root/'resume.pt').exists() or (root/'result.json').exists() or (root/'SMOKE_PASSED.json').exists():
            raise RuntimeError('unexpected checkpoint or completed endpoint')
        archive = ROOT/f'artifacts/NCM-{n:03d}_attempt_{old}_storage_failed'
        if not root.is_dir() or archive.exists(): raise RuntimeError('unexpected failed-attempt layout')
        current = job(child)
        if current['JobState']!='PENDING' or current['RunTime']!='00:00:00': raise RuntimeError('child already started')
        r['before'][str(child)] = current
        r['archives'].append({'source':str(root),'destination':str(archive),
                              'files':{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}})
    DEST.parent.mkdir(parents=True,exist_ok=True)
    def save(): DEST.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    save()  # Registration precedes the first mutation/submission.
    run(['scontrol','--clusters=htc','hold',','.join(str(x[2]) for x in rows)])
    for archive in r['archives']:
        Path(archive['source']).rename(archive['destination']); archive['moved']=True; save()
    for n,old,child in rows:
        jid = int(run(['sbatch','--clusters=htc','--hold','--parsable','--time=00:20:00',
            f'--job-name=NCM{n}_smoke_storage_retry',
            f'--export=ALL,NCM_DATASET_ID=NCM-{n:03d},NCM_DATASET_END_UPDATE=',
            'submit-jobs/dataset_indicator.sbatch']).split(';')[0])
        r['jobs'].append({'experiment_id':f'NCM-{n:03d}','old_failed_job':old,
                          'job_id':jid,'child_job':child,'preflight':'PASSED'}); save()
    for row in r['jobs']:
        child=row['child_job']; current=job(child)
        if current['JobState']!='PENDING' or current['RunTime']!='00:00:00': raise RuntimeError('child changed')
        run(['scontrol','--clusters=htc','update',f'JobId={child}',f'Dependency=afterok:{row["job_id"]}'])
        r.setdefault('after',{})[str(child)]=job(child); save()
    for eid,digest in r['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/{eid}.json')!=digest: raise RuntimeError('manifest changed')
    run(['scontrol','--clusters=htc','release',','.join(str(x) for row in r['jobs'] for x in (row['job_id'],row['child_job']))])
    r['released']=True; r['released_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    print(json.dumps({'receipt':str(DEST),'jobs':r['jobs'],'released':True},indent=2))

if __name__=='__main__':main()
