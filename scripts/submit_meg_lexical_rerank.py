#!/usr/bin/env python3
"""Register both frozen decoding snapshots and today's bounded supervision."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_meg_lexical_rerank import validate


def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def state(job):
    raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}


def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC project required')
    output=ROOT/'campaign-status/meg_lexical_rerank_v1/jobs.json'
    if output.exists():raise FileExistsError(output)
    for i in [136,137]:validate(ROOT/f'experiment-manifests/NCM-{i}.json',pending=True)
    next_content=state(9216608)
    if next_content['JobState']!='PENDING' or next_content['RunTime']!='00:00:00':raise ValueError('35k writer already started')
    if '9216607' not in next_content['Dependency']:raise ValueError('unexpected content lineage edge')
    execution=json.loads((ROOT/'campaign-status/overnight_20261102/execution.json').read_text())
    queue=run(['squeue','--clusters=htc','-h','-u','glandau','-o','%i|%T'])
    rows=[line.split('|') for line in queue.splitlines() if '|' in line and line.split('|')[0] in set(map(str,execution['supervisor_jobs']))]
    running=[int(j) for j,s in rows if s=='RUNNING']; pending=sorted(int(j) for j,s in rows if s=='PENDING')
    if len(running)>1 or not pending:raise ValueError('unexpected controller-window boundary; inspect manually')
    for job in pending:run(['scontrol','--clusters=htc','hold',str(job)])
    output.parent.mkdir(parents=True,exist_ok=True)
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'authorization':'2026-11-02 user authorizes creative follow-up experiments and execution',
             'before_content35000':next_content,'held_pending_supervisor_jobs':pending,
             'campaign_gpu_cap':4,'new_training_updates':0,'final_test_opened':False,
             'handoff_source_sha256':hashlib.sha256((ROOT/'scripts/handoff_ranking_supervision.py').read_bytes()).hexdigest(),
             'jobs':[],'released':False}
    def save():output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    save()
    def submit(name,dependency,command,*,gpu=False,wall='00:30:00'):
        args=['sbatch','--clusters=htc','--hold','--parsable','--qos=standard','--account=engs-pnpl',
              '--job-name='+name,'--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err']
        if dependency:args.append('--dependency='+dependency)
        if gpu:
            args+=['--export=ALL,NCM_RANK_UPDATE='+str(command),'submit-jobs/meg_lexical_rerank.sbatch']
        else:
            wrap=f'cd {ROOT} && export PYTHONPATH={ROOT}:{ROOT}/scripts PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 && exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {command}'
            args+=['--partition=short,interactive','--exclude=htc-g010','--cpus-per-task=1','--mem=8G','--time='+wall,'--wrap='+wrap]
        job=int(run(args).split(';')[0]);receipt['jobs'].append({'job_id':job,'name':name,'dependency':dependency,'gpu':gpu});save();return job
    s30=submit('NCM124_seal30000','afterok:9216607','scripts/seal_content_ranking_checkpoint.py --update 30000 --source-job 9216607')
    receipt['snapshot30000']=s30;save()
    s60=submit('NCM124_seal60000','afterok:9216614','scripts/seal_content_ranking_checkpoint.py --update 60000 --source-job 9216614')
    receipt['snapshot60000']=s60;save()
    r30=submit('NCM136_137_rank30000','afterok:'+str(s30),30000,gpu=True)
    receipt['ranking30000']=r30;save()
    r60=submit('NCM136_137_rank60000',f'afterok:{s60},afterany:{r30}',60000,gpu=True)
    receipt['ranking60000']=r60;save()
    handoff=submit('NCM_day_supervision_handoff','afterany:'+str(running[0]) if running else None,
                   'scripts/handoff_ranking_supervision.py --receipt '+str(output))
    receipt['handoff_job']=handoff;save()
    run(['scontrol','--clusters=htc','update','JobId=9216608',f'Dependency=afterok:9216607:{s30},afterany:{r30}'])
    run(['scontrol','--clusters=htc','update',f'JobId={pending[0]}',f'Dependency=afterok:{handoff}'])
    # Add eight bounded one-hour windows to each existing CPU chain for today.
    for kind,last in [('supervisor',execution['supervisor_jobs'][-1]),('metrics',execution['metric_jobs'][-1])]:
        for index in range(8):
            command=('scripts/supervise_registered_overnight.py --config campaign-status/overnight_20261102/supervisor_config.json --output-dir campaign-status/overnight_20261102/supervision --execute-recoveries' if kind=='supervisor' else
                     'scripts/monitor_registered_campaign.py --config campaign-status/overnight_20261102/monitor_config.json --output-dir campaign-status/overnight_20261102/observations')
            last=submit(f'NCM_day_{kind}_{index:02d}','afterany:'+str(last),command+' --iterations 6 --interval-seconds 600',wall='01:00:00')
    receipt['after_content35000']=state(9216608);receipt['controller_next']=state(pending[0]);save()
    # Persist identities and edges before any child writer becomes eligible.
    run(['scontrol','--clusters=htc','release',','.join(map(str,[j['job_id'] for j in receipt['jobs']]+pending+[9216608]))])
    receipt['released']=True;receipt['released_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
