#!/usr/bin/env python3
"""Register short CPU-only overnight supervisor/monitor chains before release."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def state(job):
    raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}


def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('registered ARC project required')
    output=ROOT/'campaign-status/overnight_20261102/cpu_chunk_jobs.json'
    if output.exists():raise FileExistsError(output)
    before={str(j):state(j) for j in [9226401,9226402]}
    if any(s['JobState']!='PENDING' or s['RunTime']!='00:00:00' for s in before.values()):
        raise ValueError('original long CPU job started; inspect before replacing')
    config=json.loads((ROOT/'campaign-status/overnight_20261102/supervisor_config.json').read_text())
    if hashlib.sha256((ROOT/'scripts/supervise_registered_overnight.py').read_bytes()).hexdigest()!=config['source_sha256']:
        raise ValueError('supervisor source binding changed')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'authorization':'user requests reliable overnight execution',
             'classification':'CPU_ONLY_SCHEDULER_BACKFILL_CORRECTION',
             'reason':'Twelve-hour CPU reservation deferred beyond tonight; use bounded one-hour windows.',
             'before':before,'gpu_count':0,'jobs':[],'released':False,'scientific_change':False}
    def save():
        output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    save()
    for kind in ['supervisor','metrics']:
        previous=None if kind=='supervisor' else 9224252
        for index in range(12):
            if kind=='supervisor':
                command='scripts/supervise_registered_overnight.py --config campaign-status/overnight_20261102/supervisor_config.json --output-dir campaign-status/overnight_20261102/supervision --execute-recoveries'
            else:
                command='scripts/monitor_registered_campaign.py --config campaign-status/overnight_20261102/monitor_config.json --output-dir campaign-status/overnight_20261102/observations'+(' --audit-wandb' if index==0 else '')
            wrap=f'cd {ROOT} && export PYTHONPATH={ROOT} PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 && exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {command} --iterations 6 --interval-seconds 600'
            args=['sbatch','--clusters=htc','--hold','--parsable','--partition=short,interactive',
                  '--exclude=htc-g010','--qos=standard','--account=engs-pnpl','--cpus-per-task=1',
                  '--mem=8G','--time=01:00:00',f'--job-name=NCM_night_{kind}_{index:02d}',
                  '--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err']
            if previous:args.append('--dependency=afterany:'+str(previous))
            job=int(run([*args,'--wrap='+wrap]).split(';')[0])
            receipt['jobs'].append({'kind':kind,'index':index,'job_id':job,
                                    'dependency':'afterany:'+str(previous) if previous else None,
                                    'observations':6,'interval_seconds':600,'wall_time':'01:00:00'})
            previous=job;save()
    # Remove only the verified unstarted long CPU reservations.
    run(['scancel','--clusters=htc','9226401','9226402'])
    run(['scontrol','--clusters=htc','release',','.join(str(j['job_id']) for j in receipt['jobs'])])
    receipt.update(released=True,superseded_cpu_jobs=[9226401,9226402]);save()
    print(json.dumps({'receipt':str(output),'released':True,'jobs':receipt['jobs']},indent=2))


if __name__=='__main__':main()
