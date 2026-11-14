#!/usr/bin/env python3
"""Finite four-lane scheduler: inspect exact completion, then advance one arm."""
import argparse
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/principled_start_20261110'


def run(args):return subprocess.check_output(args,text=True,cwd=ROOT).strip()
def read(path):return json.loads(Path(path).read_text())
def save(path,data):
    tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--finished-job',type=int)
    args=p.parse_args();protocol=read(ROOT/'experiment-manifests/principled_execution_v1.json')
    if args.family not in protocol['families']:raise ValueError('Unregistered family')
    for rel,h in protocol['sources'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise ValueError('Source drift:'+rel)
    registration=read(OUT/'model_registration.json')
    if hashlib.sha256((ROOT/'experiment-manifests/principled_execution_v1.json').read_bytes()).hexdigest()!=registration['execution_protocol_sha256']:
        raise ValueError('Execution protocol changed')
    lock=(OUT/f'lane_{args.family}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger_path=OUT/f'lane_{args.family}.json'
    ledger=read(ledger_path) if ledger_path.exists() else {'family':args.family,'jobs':[],'events':[]}
    sequences=registration['arms'][args.family]
    if not ledger['jobs']:
        if args.finished_job:raise ValueError('Unknown completion')
        eid=sequences['82'][0];m=read(ROOT/f'experiment-manifests/{eid}.json');end=m['segment_ends'][0];attempt=1
    else:
        prior=ledger['jobs'][-1]
        if prior['job_id']!=args.finished_job:raise ValueError('Duplicate/stale controller; inspect ledger')
        raw=run(['sacct','--clusters=htc','-n','-X','-P','-j',str(args.finished_job),'--format=JobIDRaw,State,ExitCode'])
        matches=[line.split('|') for line in raw.splitlines() if line.split('|')[0]==str(args.finished_job)]
        if len(matches)!=1:raise ValueError('Missing final scheduler accounting')
        state=matches[0][1].split()[0];exitcode=matches[0][2]
        eid=prior['experiment_id'];end=prior['end_update'];attempt=prior['attempt'];m=read(ROOT/f'experiment-manifests/{eid}.json')
        folder=Path(m['artifact_root']);record_path=folder/('result.json' if end==m['updates'] else f'SEGMENT_{end:06d}.json')
        record=read(record_path) if record_path.exists() else None
        ok=state=='COMPLETED' and exitcode=='0:0' and record is not None
        if ok:
            manifest_hash=hashlib.sha256((ROOT/f'experiment-manifests/{eid}.json').read_bytes()).hexdigest()
            if record['manifest_sha256']!=manifest_hash or record['update']!=end:raise ValueError('Completion identity changed')
            ok=record['status'] in ['PASSED','SEGMENT_COMPLETE','COMPLETED_FIXED60']
        event={'job_id':args.finished_job,'experiment_id':eid,'state':state,'exitcode':exitcode,
               'record_status':record.get('status') if record else None,
               'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        ledger['events'].append(event)
        if not ok and state in protocol['infrastructure_retry_states'] and attempt==1:
            attempt=2
        else:
            # A scientific or implementation failure never gets a generic retry.
            # Preserve both planned seeds even if one completes a negative gate.
            sequence=sequences[str(m['seed'])];index=sequence.index(eid)
            if ok and end<m['updates']:
                end=m['segment_ends'][m['segment_ends'].index(end)+1];attempt=1
            elif ok and index<3:
                eid=sequence[index+1];m=read(ROOT/f'experiment-manifests/{eid}.json');end=m['segment_ends'][0];attempt=1
            elif m['seed']==82:
                eid=sequences['83'][0];m=read(ROOT/f'experiment-manifests/{eid}.json');end=m['segment_ends'][0];attempt=1
            else:
                ledger['status']='LANE_FINISHED';save(ledger_path,ledger)
                subprocess.run([sys.executable,'scripts/select_principled_epochs.py'],cwd=ROOT,check=True)
                print(json.dumps({'status':'LANE_FINISHED','family':args.family}),flush=True);return
    jobname=f'PNT_{args.family}_s{m["seed"]}_{m["phase"]}_{end}_a{attempt}'
    cmd=['sbatch','--clusters=htc','--hold','--parsable',f'--job-name={jobname}',
         '--time='+('00:45:00' if m['phase']=='smoke' else '08:00:00' if m['phase']!='capacity32' else '12:00:00'),
         f'--export=ALL,PNT_MANIFEST=experiment-manifests/{eid}.json,PNT_END={end}',
         'submit-jobs/principled_model.sbatch']
    job=int(run(cmd).split(';')[0])
    entry={'job_id':job,'experiment_id':eid,'end_update':end,'attempt':attempt,'command':cmd,'released':False}
    ledger['jobs'].append(entry);ledger['status']='HELD_PROOF';save(ledger_path,ledger)
    queue=run(['squeue','--clusters=htc','-h','-u','glandau','-o','%i|%j|%Z'])
    gpu_jobs=[];families=[]
    for line in queue.splitlines():
        jid,name,workdir=line.split('|')
        if workdir!=str(ROOT):continue
        details=run(['scontrol','--clusters=htc','show','job',jid,'-o'])
        if 'gres/gpu' in details or 'TresPerNode=gpu:' in details:
            gpu_jobs.append(jid)
            match=re.match(r'PNT_(O768|O3072|DIRECT|T5O768)_',name)
            if not match:raise ValueError('Unregistered competing BrainNCM GPU job remains')
            families.append(match.group(1))
    if len(gpu_jobs)>4 or len(families)!=len(set(families)):
        raise ValueError('Four-lane resource proof failed; leave job held')
    entry['global_GPU_jobs_held']=gpu_jobs
    callback=['sbatch','--clusters=htc','--hold','--parsable',f'--dependency=afterany:{job}',
              f'--job-name=PNT_route_{args.family}',
              f'--export=ALL,PNT_FAMILY={args.family},PNT_FINISHED={job}',
              'submit-jobs/principled_route.sbatch']
    controller=int(run(callback).split(';')[0]);entry['controller_job_id']=controller
    save(ledger_path,ledger)
    run(['scontrol','--clusters=htc','release',str(controller)])
    run(['scontrol','--clusters=htc','release',str(job)])
    entry['released']=True;ledger['status']='SCHEDULED';save(ledger_path,ledger)
    print(json.dumps(entry,indent=2),flush=True)


if __name__=='__main__':main()
