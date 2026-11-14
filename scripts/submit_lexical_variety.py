#!/usr/bin/env python3
"""Register held variety jobs on the free terminal-margin lane; preserve recovery."""
import datetime,fcntl,hashlib,json,re,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/lexical_variety_20261104';BASE=ROOT/'campaign-status/overnight_20261102'
PYTHON='/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def live(j):
    raw=run(['scontrol','--clusters=htc','show','job',str(j),'-o']);return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}

def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC only')
    path=OUT/'jobs.json'
    if path.exists():raise FileExistsError('Inspect recorded submission instead of duplicating')
    reg=read(OUT/'registration.json')
    if reg['submitter_sha256']!=sha(__file__):raise ValueError('Operator source changed')
    for eid,h in reg['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/NCM-{eid}.json')!=h:raise ValueError('Registration changed')
    preflight=run([PYTHON,'scripts/run_lexical_variety.py','--preflight-only'])
    config=read(BASE/'supervision/active_config.json');margin=max((s for s in config['jobs'] if s['experiment_id']=='NCM-131'),key=lambda s:s['completion_updates'])
    predecessor=margin['job_id']
    accounted=run(['sacct','--clusters=htc','-n','-X','-P','-j',str(predecessor),'--format=JobIDRaw,State,ExitCode'])
    completed=[line.split('|') for line in accounted.splitlines() if line.startswith(str(predecessor)+'|')]
    if margin['completion_updates']!=60000 or len(completed)!=1 or completed[0][1:3]!=['COMPLETED','0:0']:raise ValueError('Terminal margin lane is not complete')
    endpoint=read(ROOT/'artifacts/NCM-131/result.json')
    if (endpoint.get('status')!='COMPLETED_HISTORICAL_DIAGNOSTIC' or endpoint.get('updates_completed')!=60000
        or endpoint.get('manifest_sha256')!=margin['manifest_sha256']):raise ValueError('Terminal endpoint missing or lineage differs')
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in queue.splitlines()]
    def observer(name):return name.startswith(('NCM_observe_bundle_','NCM_observe_ext_'))
    future=[int(j) for j,n,s in rows if observer(n) and s=='PENDING'];active=[int(j) for j,n,s in rows if observer(n) and s in {'RUNNING','COMPLETING'}]
    if len(active)>1:raise ValueError('Duplicate observation workers')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preflight':preflight,'terminal_margin_resource_predecessor':predecessor,
        'terminal_margin_accounting':accounted,'resource_predecessor_fulfilled':True,'physical_predecessor_edge':'Already completed and purged from live scheduler; completion verified in accounting and registered endpoint.',
        'queue_before':queue.splitlines(),'future_observers_held':future,'cpu_observer_stopped_only':active,'active_models_interrupted':0,'campaign_gpu_cap':4,'new_jobs':[],'released':False,'final_test_opened':False}
    save(path,receipt)
    for j in future:run(['scontrol','--clusters=htc','hold',str(j)])
    for j in active:run(['scancel','--clusters=htc',str(j)])
    for _ in range(30):
        running=run(['squeue','--clusters=htc','-u','glandau','-h','-t','RUNNING,COMPLETING','-o','%i']).splitlines()
        if not set(map(str,active)).intersection(running):break
        time.sleep(1)
    else:raise RuntimeError('Observer has not stopped')
    with (BASE/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=read(BASE/'supervision/active_config.json');monitor=read(BASE/'monitor_config.json')
        if config['max_exact_retries']!=2:raise ValueError('Training recovery budget changed')
        save(OUT/'supervision_before.json',config);save(OUT/'monitor_before.json',monitor)
        def submit(args,role):
            jid=int(run(['sbatch','--clusters=htc','--parsable','--hold',*args]).split(';')[0]);receipt['new_jobs'].append({'job_id':jid,'role':role});save(path,receipt);return jid
        first=submit(['--job-name=NCM183_185_word_variety','submit-jobs/lexical_variety.sbatch'],'three_arm_frozen_factorial_attempt1')
        retry=submit(['--job-name=NCM183_variety_infra_only','--dependency=afterany:'+str(first),'--export=ALL,NCM_VARIETY_PREVIOUS_ATTEMPT='+str(first),'submit-jobs/lexical_variety.sbatch'],'single_infrastructure_retry_or_skip')
        scorer=submit(['--job-name=NCM186_187_variety_metrics','--dependency=afterany:'+str(retry),'submit-jobs/lexical_variety_metrics.sbatch'],'guarded_coverage_full_comparison_and_publication')
        for entry in receipt['new_jobs']:
            d=live(entry['job_id']);gpu='gres/gpu=1' in d.get('TRES','')
            if d['JobState']!='PENDING' or d['RunTime']!='00:00:00' or gpu!=(entry['job_id'] in [first,retry]):raise ValueError('Held job resource audit failed')
            entry['held_resource_audit']=d
        receipt['graph_verified']=True;save(path,receipt)
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+[first,retry,scorer]));config['lexical_variety_registration']=str(OUT/'registration.json');save(BASE/'supervision/active_config.json',config)
        monitor['job_ids']=sorted(set(j for j in monitor['job_ids'] if j not in active)|{first,retry,scorer});save(BASE/'monitor_config.json',monitor)
        for entry in receipt['new_jobs']:run(['scontrol','--clusters=htc','release',str(entry['job_id'])]);entry['released']=True;save(path,receipt)
    for j in future:run(['scontrol','--clusters=htc','release',str(j)])
    receipt['released']=True;receipt['observations_resumed']=future;save(path,receipt)
    print(json.dumps({'status':'RELEASED','jobs':[(x['job_id'],x['role']) for x in receipt['new_jobs']],'observers_resumed':future}))

if __name__=='__main__':main()
