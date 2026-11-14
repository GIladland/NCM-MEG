#!/usr/bin/env python3
"""Finish an unreleased registration after the old CPU chain reached its last window."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
def run(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()

def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    path=ROOT/'campaign-status/decoder_lexical_v1/jobs.json'
    receipt=json.loads(path.read_text())
    if receipt['released'] or receipt['cpu_jobs'] or len(receipt['jobs'])!=30:
        raise ValueError('requires the exact unreleased, fully registered science queue')
    for j in receipt['jobs']:
        if hashlib.sha256((ROOT/f"experiment-manifests/{j['experiment_id']}.json").read_bytes()).hexdigest()!=j['manifest_sha256']:
            raise ValueError('manifest changed')
        raw=run(['scontrol','--clusters=htc','show','job',str(j['job_id']),'-o'])
        if 'JobState=PENDING' not in raw or 'Priority=0 ' not in raw:raise ValueError('new job no longer held')
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in queue.splitlines() if len(line.split('|'))==3]
    controllers=[r for r in rows if re.match(r'NCM_(night|day)_supervisor_',r[1])]
    running=[int(j) for j,n,s in controllers if s in {'RUNNING','COMPLETING'}]
    pending=sorted(int(j) for j,n,s in controllers if s=='PENDING')
    if len(running)>1:raise ValueError('multiple controllers')
    for job in pending:run(['scontrol','--clusters=htc','update',f'JobId={job}','Priority=0'])
    def save():path.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    def cpu(name,dep,command,wall='00:30:00'):
        args=['sbatch','--clusters=htc','--hold','--parsable','--partition=short,interactive',
              '--qos=standard','--account=engs-pnpl','--exclude=htc-g010','--cpus-per-task=1',
              '--mem=8G','--time='+wall,'--job-name='+name,
              '--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err']
        if dep:args.append('--dependency='+dep)
        wrap=f'cd {ROOT} && export PYTHONPATH={ROOT}:{ROOT}/scripts PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 && exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {command}'
        job=int(run([*args,'--wrap='+wrap]).split(';')[0])
        receipt['cpu_jobs'].append({'job_id':job,'name':name,'dependency':dep});save();return job
    handoff=cpu('NCM_decoder_supervision_handoff','afterany:'+str(running[0]) if running else None,
                'scripts/handoff_decoder_lexical.py --receipt '+str(path))
    receipt['handoff_job']=handoff;receipt['held_pending_supervisors']=pending
    receipt['submission_repair']={'reason':'The last original CPU controller window was already running; no pending window remained.',
        'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scientific_sources_or_jobs_changed':False,'current_controller_jobs':running}
    save()
    if pending:run(['scontrol','--clusters=htc','update',f'JobId={pending[0]}',f'Dependency=afterok:{handoff}'])
    metric_ids=[int(j) for j,n,s in rows if re.match(r'NCM_(night|day)_metrics_',n)]
    for kind,last in [('supervisor',pending[-1] if pending else handoff),('metrics',max(metric_ids) if metric_ids else handoff)]:
        for index in range(12):
            command=('scripts/supervise_registered_overnight.py --config campaign-status/overnight_20261102/supervisor_config.json --output-dir campaign-status/overnight_20261102/supervision --execute-recoveries' if kind=='supervisor' else
                     'scripts/monitor_registered_campaign.py --config campaign-status/overnight_20261102/monitor_config.json --output-dir campaign-status/overnight_20261102/observations')
            last=cpu(f'NCM_decoder_{kind}_{index:02d}','afterany:'+str(last),command+' --iterations 6 --interval-seconds 600','01:00:00')
    ids=[j['job_id'] for j in receipt['jobs']]+[j['job_id'] for j in receipt['cpu_jobs']]+pending+[9226395,9216612]
    run(['scontrol','--clusters=htc','release',','.join(map(str,ids))])
    receipt['released']=True;receipt['released_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    print(json.dumps({'released':True,'science_jobs':30,'cpu_jobs':len(receipt['cpu_jobs']),'handoff':handoff}))

if __name__=='__main__':main()
