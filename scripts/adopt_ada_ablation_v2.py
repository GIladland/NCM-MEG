#!/usr/bin/env python3
"""Replace pending CPU callbacks to include the contrastive-only registration."""
import datetime
import fcntl
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/contrastive_only_20261111'
COMMON=ROOT/'campaign-status/no_ada_20261111'


def run(args):
    return subprocess.check_output(args,cwd=ROOT,text=True).strip()


def save(path,data):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def main():
    receipt_path=OUT/'routing_adoption.json'
    if receipt_path.exists():
        raise FileExistsError('Already adopted; inspect receipt')
    if json.loads((OUT/'preflight.json').read_text())['status']!='PASSED':
        raise ValueError('Preflight must pass')
    with (COMMON/'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=[]
        for folder in [ROOT/'campaign-status/principled_start_20261110',COMMON]:
            for path in folder.glob('lane_*.json'):
                ledger=json.loads(path.read_text())
                if not ledger['jobs']:
                    continue
                prior=ledger['jobs'][-1]
                if ledger.get('processed_job_id')==prior['job_id']:
                    continue
                cid=prior['controller_job_id']
                detail=run(['scontrol','--clusters=htc','show','job',str(cid),'-o'])
                if ('JobState=PENDING ' not in detail or 'RunTime=00:00:00 ' not in detail
                        or 'UserId=glandau(' not in detail
                        or f'Dependency=afterany:{prior["job_id"]}' not in detail):
                    raise ValueError('CPU callback active or identity changed; retry after it finishes')
                records.append({'ledger_path':str(path),'finished_job':prior['job_id'],
                    'old_controller':cid,'old_details':detail})
        if not records or len(records)>4:
            raise ValueError('Unexpected active resource graph')
        save(OUT/'routing_adoption_prelaunch.json',{'records':records})
        for r in records:
            run(['scontrol','--clusters=htc','hold',str(r['old_controller'])])
            detail=run(['scontrol','--clusters=htc','show','job',str(r['old_controller']),'-o'])
            if 'JobState=PENDING ' not in detail or 'RunTime=00:00:00 ' not in detail:
                raise ValueError('Callback raced; inspect held graph')
        for r in records:
            cmd=['sbatch','--clusters=htc','--hold','--parsable',
                '--dependency=afterany:'+str(r['finished_job']),
                '--job-name=NAD_dispatch_v2','submit-jobs/ada_ablation_dispatch_v2.sbatch']
            r['new_controller']=int(run(cmd).split(';')[0])
        receipt={'status':'HELD_REPLACEMENTS_REGISTERED',
            'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'records':records,
            'model_jobs_cancelled':0,'scientific_sources_changed':False,
            'maximum_total_GPU_jobs':4,'maximum_ablation_GPU_jobs':1,'confirmation_opened':False}
        save(receipt_path,receipt)
        for r in records:
            path=Path(r['ledger_path'])
            ledger=json.loads(path.read_text())
            ledger['jobs'][-1]['v1_controller_job_id']=r['old_controller']
            ledger['jobs'][-1]['controller_job_id']=r['new_controller']
            ledger['operational_routing_amendment_v2']=str(receipt_path)
            save(path,ledger)
        for r in records:
            run(['scancel','--clusters=htc',str(r['old_controller'])])
        receipt['status']='APPLIED_VERIFIED'
        save(receipt_path,receipt)
        for r in records:
            run(['scontrol','--clusters=htc','release',str(r['new_controller'])])
    subprocess.run(['python','scripts/dispatch_ada_ablation_v2.py'],cwd=ROOT,check=True)
    print(json.dumps({'status':'APPLIED_VERIFIED','CPU_callbacks_replaced':len(records),'model_jobs_cancelled':0}))


if __name__=='__main__':
    main()
