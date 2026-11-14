#!/usr/bin/env python3
"""Register held jobs, prioritize content continuation, preserve four GPU lanes."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_moth_content import validate,validate_ranking,sha
def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def state(job):return dict(re.findall(r'(\S+?)=(\S+)',run(['scontrol','--clusters=htc','show','job',str(job),'-o'])))
def clean(dep):return re.sub(r'\([^)]*\)','',dep)
def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    path=ROOT/'campaign-status/moth_content_v1/jobs.json'
    if path.exists():raise FileExistsError('preserve registration')
    for n in range(151,157):
        (validate_ranking if n>=155 else validate)(ROOT/f'experiment-manifests/NCM-{n}.json',pending=True)
        print('FULL_PREFLIGHT_PASSED NCM-'+str(n),flush=True)
    if shutil.disk_usage(ROOT).free<12*1024**3:raise ValueError('insufficient checkpoint space for this registered arm')
    active=json.loads((ROOT/'campaign-status/overnight_20261102/supervision/active_config.json').read_text())
    def actual(eid,target):
        matches=[j for j in active['jobs'] if j['experiment_id']==eid and j['target']==target]
        if len(matches)!=1:raise ValueError('missing current registered lineage')
        return matches[0]['job_id']
    a4=actual('NCM-143',5000);b4=actual('NCM-147',5000);a32=actual('NCM-144',10000);b32=actual('NCM-148',10000)
    existing={str(j):state(j) for j in [9226395,9216612,9216613,9216614,b4,a32,b32]}
    if any(s['JobState']!='PENDING' or s['RunTime']!='00:00:00' for s in existing.values()):raise ValueError('pending boundary changed; do not touch active writer')
    r={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorization':'2026-11-02 explicit further training and MOTH interleaving request',
       'full_remote_preflight':'PASSED_ALL_SIX','campaign_gpu_cap':4,'original_pending':existing,'jobs':[],'cpu_jobs':[],
       'handoff_source_sha256':sha(ROOT/'scripts/handoff_moth_content.py'),'released':False,'active_writers_interrupted':False,'final_test_opened':False}
    def save():path.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    save()
    def cpu(name,dep,command,wall='00:30:00',science_record=None):
        args=['sbatch','--clusters=htc','--hold','--parsable','--partition=short,interactive','--qos=standard','--account=engs-pnpl',
              '--exclude=htc-g010','--cpus-per-task=1','--mem=8G','--time='+wall,'--job-name='+name,'--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err']
        if dep:args.append('--dependency='+dep)
        wrap=f'cd {ROOT} && export PYTHONPATH={ROOT}:{ROOT}/scripts PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 && exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {command}'
        job=int(run([*args,'--wrap='+wrap]).split(';')[0]);record={'job_id':job,'name':name,'dependency':dep}
        if science_record:record.update(science_record);r['jobs'].append(record)
        else:r['cpu_jobs'].append(record)
        save();return job
    def gpu(eid,target,dep=None,kind='training'):
        m=json.loads((ROOT/f'experiment-manifests/{eid}.json').read_text());phase=m['wandb']['phase']
        env=({'NCM_MOTH_CONTENT_ID':eid,'NCM_MOTH_CONTENT_END_UPDATE':str(target) if phase=='full' else ''} if kind=='training' else {'NCM_MOTH_RANK_UPDATE':str(target)})
        args=['sbatch','--clusters=htc','--hold','--parsable','--job-name='+eid.replace('-','')+'_moth_content_'+str(target),
              '--time='+('00:45:00' if phase=='smoke' else '06:00:00' if phase=='full' else '03:00:00' if kind=='ranking' else '12:00:00'),
              '--export=ALL,'+','.join(k+'='+v for k,v in env.items())]
        if dep:args.append('--dependency='+dep)
        job=int(run([*args,'submit-jobs/moth_content.sbatch' if kind=='training' else 'submit-jobs/moth_content_ranking.sbatch']).split(';')[0])
        r['jobs'].append({'job_id':job,'experiment_id':eid,'target':target,'kind':kind,'phase':phase,'environment':env,
                          'dependency':dep,'manifest_sha256':sha(ROOT/f'experiment-manifests/{eid}.json')});save();return job
    previous=None
    for eid,target in [('NCM-151',2),('NCM-152',5000),('NCM-153',10000)]:previous=gpu(eid,target,'afterok:'+str(previous) if previous else None)
    next_extra=[]
    for target in range(5000,60001,5000):
        dep=','.join(['afterok:'+str(previous),*next_extra]);previous=gpu('NCM-154',target,dep);next_extra=[]
        if target in [30000,60000]:
            sealed=cpu('NCM154_seal'+str(target),'afterok:'+str(previous),f'scripts/seal_moth_content_checkpoint.py --update {target} --source-job {previous}',
                science_record={'kind':'snapshot','experiment_id':'NCM-154','target':target})
            ranked=gpu('NCM-156',target,'afterok:'+str(sealed),kind='ranking')
            next_extra=['afterok:'+str(sealed),'afterany:'+str(ranked)]
    # CFG cannot occupy this lane until every mixed allocation has finished.
    run(['scontrol','--clusters=htc','update','JobId=9226395','Dependency=afterany:'+':'.join(str(j['job_id']) for j in r['jobs'])])
    # Keep the currently running gate and the first content50k barrier intact.
    run(['scontrol','--clusters=htc','update','JobId=9216613','Dependency=afterok:9216612'])
    run(['scontrol','--clusters=htc','update','JobId=9216614','Dependency=afterok:9216613'])
    # Once original content/ranking finishes, serialize the remaining decoder gates.
    run(['scontrol','--clusters=htc','update',f'JobId={b4}','Dependency=afterany:9234594'])
    run(['scontrol','--clusters=htc','update',f'JobId={a32}',f'Dependency=afterok:{a4},afterok:{b4},afterany:9234594'])
    run(['scontrol','--clusters=htc','update',f'JobId={b32}',f'Dependency=afterok:{b4},afterok:{a32},afterany:9234594'])
    decoder=ROOT/'campaign-status/decoder_lexical_v1/jobs.json';old=json.loads(decoder.read_text())
    (path.parent/'decoder_pacing_before.json').write_text(json.dumps(old,indent=2,sort_keys=True)+'\n')
    old['pacing_edges'] += [{'from_job_id':b4,'to_job_id':a32},{'from_job_id':a32,'to_job_id':b32}]
    old['content_priority_amendment']={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'reason':'User prioritizes further content training; keep the live gate, then content50/55/60/ranking before pending decoder gates.',
        'scientific_prerequisites_preserved':True,'new_optional_pacing_edges':[[b4,a32],[a32,b32]]}
    decoder.write_text(json.dumps(old,indent=2,sort_keys=True)+'\n')
    r['after_pending']={str(j):state(j) for j in map(int,existing)};save()
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in queue.splitlines() if len(line.split('|'))==3]
    pattern=r'NCM_(night|day|decoder)_supervisor_'
    pending=sorted(int(j) for j,n,s in rows if re.match(pattern,n) and s=='PENDING')
    for job in pending:run(['scontrol','--clusters=htc','update',f'JobId={job}','Priority=0'])
    fresh=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in fresh.splitlines() if len(line.split('|'))==3]
    running=[int(j) for j,n,s in rows if re.match(pattern,n) and s in {'RUNNING','COMPLETING'}]
    pending=sorted(int(j) for j,n,s in rows if re.match(pattern,n) and s=='PENDING')
    if len(running)>1:raise ValueError('multiple current controllers')
    handoff=cpu('NCM_moth_content_handoff','afterany:'+str(running[0]) if running else None,'scripts/handoff_moth_content.py --receipt '+str(path))
    r['handoff_job']=handoff;r['held_pending_supervisors']=pending;save()
    if pending:run(['scontrol','--clusters=htc','update',f'JobId={pending[0]}',f'Dependency=afterok:{handoff}'])
    metrics=[int(j) for j,n,s in rows if re.match(r'NCM_(night|day|decoder)_metrics_',n)]
    for kind,last in [('supervisor',pending[-1] if pending else handoff),('metrics',max(metrics) if metrics else handoff)]:
        for index in range(12):
            cmd=('scripts/supervise_registered_overnight.py --config campaign-status/overnight_20261102/supervisor_config.json --output-dir campaign-status/overnight_20261102/supervision --execute-recoveries' if kind=='supervisor' else
                 'scripts/monitor_registered_campaign.py --config campaign-status/overnight_20261102/monitor_config.json --output-dir campaign-status/overnight_20261102/observations')
            last=cpu(f'NCM_moth_content_{kind}_{index:02d}','afterany:'+str(last),cmd+' --iterations 6 --interval-seconds 600','01:00:00')
    ids=[j['job_id'] for j in r['jobs']]+[j['job_id'] for j in r['cpu_jobs']]+pending+[9226395]
    run(['scontrol','--clusters=htc','release',','.join(map(str,ids))])
    r.update(released=True,released_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    print(json.dumps({'released':True,'training_stages_and_segments':15,'frozen_ranking_jobs':2,'snapshot_jobs':2,'handoff':handoff,'jobs_receipt':str(path)}),flush=True)
if __name__=='__main__':main()
