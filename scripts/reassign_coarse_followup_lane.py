#!/usr/bin/env python3
"""Operational pacing amendment: use the completed MOTH lane before H100 replay."""
import datetime,fcntl,hashlib,json,re,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/coarse_followup_20261104'
BASE=ROOT/'campaign-status/overnight_20261102'
def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def live(j):
    raw=run(['scontrol','--clusters=htc','show','job',str(j),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}

def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC only')
    path=OUT/'lane_reassignment.json'
    if path.exists():raise FileExistsError('Inspect existing amendment; do not repeat')
    reg=read(OUT/'lane_reassignment_registration.json')
    if reg['source_sha256']!=sha(__file__):raise ValueError('Operator source differs')
    for eid,h in read(OUT/'registration.json')['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/NCM-{eid}.json')!=h:raise ValueError('Scientific manifest changed')
    first,retry=9256217,9256218
    future=[9226395,*range(9209420,9209427)]
    observed=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[l.split('|') for l in observed.splitlines()]
    pending_cpu=[int(i) for i,n,s in rows if n.startswith('NCM_observe_bundle_') and s=='PENDING']
    active_cpu=[int(i) for i,n,s in rows if n.startswith('NCM_observe_bundle_') and s in {'RUNNING','COMPLETING'}]
    if len(active_cpu)>1:raise ValueError('More than one observation worker')
    before={str(j):live(j) for j in [first,retry,*future]}
    if any(d['JobState']!='PENDING' or d['RunTime']!='00:00:00' for d in before.values()):raise ValueError('A candidate job already started; reassess without interruption')
    done=run(['sacct','--clusters=htc','-n','-X','-P','-j','9238294','--format=JobIDRaw,State,ExitCode'])
    if '9238294|COMPLETED|0:0' not in done:raise ValueError('MOTH lane terminal evaluation incomplete')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'before':before,
             'old_pacing_predecessor':9224145,'new_lane_completed_predecessor':9238294,
             'reason':reg['reason'],'active_models_interrupted':0,'cpu_observer_stopped_only':active_cpu,
             'pending_observer_windows_retained':pending_cpu,'scientific_sources_or_gates_changed':False,
             'campaign_gpu_cap':4,'released':False,'final_test_opened':False}
    save(path,receipt)
    for j in [first,*future,*pending_cpu]:run(['scontrol','--clusters=htc','hold',str(j)])
    # If a race started a scientific writer, stop before changing dependencies.
    for j in [first,*future]:
        d=live(j)
        if d['JobState']!='PENDING' or d['RunTime']!='00:00:00':raise ValueError('Writer raced the hold; leave for review')
    for j in active_cpu:run(['scancel','--clusters=htc',str(j)])
    for _ in range(30):
        active=run(['squeue','--clusters=htc','-u','glandau','-h','-t','RUNNING,COMPLETING','-o','%i']).splitlines()
        if not set(map(str,active_cpu)).intersection(active):break
        time.sleep(1)
    else:raise RuntimeError('CPU observer has not stopped')
    with (BASE/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=read(BASE/'supervision/active_config.json');save(OUT/'supervision_before_lane_reassignment.json',config)
        if config['max_exact_retries']!=2:raise ValueError('Training recovery budget changed')
        # Serialize every later allocation on the vacated MOTH lane after both
        # frozen attempts, preserving all existing scientific prerequisites.
        for j in future:
            dep=re.sub(r'\([^)]*\)','',before[str(j)].get('Dependency',''))
            if dep in {'(null)',''}:dep=''
            dep=(dep+',' if dep else '')+'afterany:'+str(retry)
            run(['scontrol','--clusters=htc','update',f'JobId={j}','Dependency='+dep])
        run(['scontrol','--clusters=htc','update',f'JobId={first}','Dependency=afterok:9238294'])
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+future+[first,retry]))
        config['coarse_followup_lane_amendment']=str(OUT/'lane_reassignment_registration.json')
        save(BASE/'supervision/active_config.json',config)
        monitor=read(BASE/'monitor_config.json');save(OUT/'monitor_before_lane_reassignment.json',monitor)
        monitor['job_ids']=[j for j in monitor['job_ids'] if j not in active_cpu]
        save(BASE/'monitor_config.json',monitor)
        receipt['after']={str(j):live(j) for j in [first,retry,*future]}
        if any('afterany:'+str(retry) not in receipt['after'][str(j)].get('Dependency','') for j in future):raise ValueError('Missing direct lane barrier')
        receipt['graph_verified']=True;save(path,receipt)
        for j in [*future,first]:run(['scontrol','--clusters=htc','release',str(j)])
    for j in pending_cpu:run(['scontrol','--clusters=htc','release',str(j)])
    receipt['released']=True;receipt['completed_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(path,receipt)
    print(json.dumps({'status':'REASSIGNED_RELEASED','first':first,'serial_retry':retry,'future_moth_lane':future,'observations_resumed':pending_cpu}))

if __name__=='__main__':main()
