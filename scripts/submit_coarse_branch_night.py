#!/usr/bin/env python3
"""Insert one bounded diagnostic into an existing GPU lane at a safe boundary."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/collapse_night_20261104'
BASE=ROOT/'campaign-status/overnight_20261102'


def run(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    tmp=Path(p).with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def live(j):
    raw=run(['scontrol','--clusters=htc','show','job',str(j),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}
def states(ids):
    raw=run(['sacct','--clusters=htc','-n','-X','-P','-j',','.join(map(str,ids)),'--format=JobIDRaw,State'])
    return {int(x[0]):x[1].split()[0].rstrip('+') for l in raw.splitlines() if len(x:=l.split('|'))>=2 and x[0].isdigit()}
def queue():
    return [l.split('|') for l in run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T']).splitlines() if l.split('|')[0].isdigit()]


def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC only')
    path=OUT/'gpu_jobs.json'
    if path.exists():raise FileExistsError('Submission recorded; inspect instead of duplicating')
    for n in [174,175]:
        m=read(ROOT/f'experiment-manifests/NCM-{n}.json')
        for p,h in m['sources'].items():
            if sha(ROOT/p)!=h:raise ValueError('Source changed: '+p)
    ledger_path=ROOT/'campaign-status/lexical_bn_day_20261103/jobs.json';ledger=read(ledger_path)
    config=read(BASE/'supervision/active_config.json')
    if config['max_exact_retries']!=2:raise ValueError('Original recovery budget changed')
    order=ledger.get('single_lane_gpu_order',ledger['lane_gpu_order'])
    replacements={old:s['job_id'] for s in config['jobs'] for old in s.get('attempts',[])}
    order=list(dict.fromkeys(replacements.get(j,j) for j in order));st=states(order)
    insertion=next((i for i,j in enumerate(order) if st.get(j)=='PENDING'),len(order))
    if any(st.get(j) in {'RUNNING','COMPLETING'} for j in order[insertion:]):raise ValueError('Lane order does not serialize current writers')
    before=order[:insertion];future=order[insertion:]
    if any(st.get(j)!='PENDING' for j in future):raise ValueError('Unexpected future lane state')
    wait=[j for j in before if st.get(j) in {'RUNNING','COMPLETING','PENDING'}]
    rows=queue();pending_cpu=[int(j) for j,n,s in rows if n.startswith('NCM_observe_bundle_') and s=='PENDING']
    running_cpu=[int(j) for j,n,s in rows if n.startswith('NCM_observe_bundle_') and s in {'RUNNING','COMPLETING'}]
    if len(running_cpu)>1:raise ValueError('Multiple observation bundles')
    r={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'submitter_sha256':sha(__file__),
       'manifest_sha256':{str(n):sha(ROOT/f'experiment-manifests/NCM-{n}.json') for n in [174,175,176]},
       'campaign_gpu_cap':4,'active_scientific_writers_interrupted':False,'insert_before':future[0] if future else None,
       'prefix_wait_jobs':wait,'before_future':{str(j):live(j) for j in future},
       'before_pending_cpu':{str(j):live(j) for j in pending_cpu},'stopped_cpu_bundles_only':running_cpu,
       'new_jobs':[],'released':False,'final_test_opened':False}
    save(path,r)
    for j in [*future,*pending_cpu]:run(['scontrol','--clusters=htc','hold',str(j)])
    for j in running_cpu:run(['scancel','--clusters=htc',str(j)])
    for _ in range(20):
        if not any(int(j) in running_cpu for j,n,s in queue()):break
        time.sleep(1)
    else:raise RuntimeError('Old CPU bundle did not stop')
    with (BASE/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=read(BASE/'supervision/active_config.json');save(OUT/'supervision_before_coarse.json',config)
        monitor=read(BASE/'monitor_config.json');save(OUT/'monitor_before_coarse.json',monitor)

        def submit(args,role):
            j=int(run(['sbatch','--clusters=htc','--parsable','--hold',*args]).split(';')[0])
            r['new_jobs'].append({'job_id':j,'role':role});save(path,r);return j
        # Wait for successful predecessor completion. On infrastructure failure,
        # the existing supervisor rewires this pending extra dependency to the
        # exact replacement; an afterany edge could race that replacement.
        dep=['--dependency=afterok:'+':'.join(map(str,wait))] if wait else []
        first=submit(['--job-name=NCM174_coarse_branch',*dep,'submit-jobs/coarse_branch.sbatch'],'coarse_attempt1')
        second=submit(['--job-name=NCM174_coarse_infra_only','--dependency=afterany:'+str(first),
                       '--export=ALL,NCM_BRANCH_PREVIOUS_ATTEMPT='+str(first),'submit-jobs/coarse_branch.sbatch'],'coarse_infrastructure_retry_or_skip')
        scorer=submit(['--job-name=NCM176_coarse_metrics','--dependency=afterany:'+str(second),
                       'submit-jobs/coarse_contender_metrics.sbatch'],'all_metric_comparison')
        for j in future:
            current=live(j)
            if current['JobState']!='PENDING' or current['RunTime']!='00:00:00':raise ValueError('Pending writer changed during handoff')
            clean=re.sub(r'\([^)]*\)','',current.get('Dependency',''))
            dependency=(clean+',' if clean else '')+'afterany:'+str(second)
            run(['scontrol','--clusters=htc','update','JobId='+str(j),'Dependency='+dependency])
            r.setdefault('after_future',{})[str(j)]=live(j);save(path,r)
        config.setdefault('extra_dependency_jobs',[]).extend([first,second,scorer])
        save(BASE/'supervision/active_config.json',config)
        monitor['job_ids']=sorted(set(monitor['job_ids']+[first,second,scorer]))
        save(BASE/'monitor_config.json',monitor)
        ledger['single_lane_gpu_order']=before+[first,second]+future
        ledger['lane_gpu_order']=before+[first,second]+future
        ledger.setdefault('jobs',[]).extend([{'job_id':first,'kind':'frozen_decode_diagnostic','scientific_arm':'coarse_branch','experiment_id':'NCM-174/175'},
                                            {'job_id':second,'kind':'infra_only_retry_or_skip','scientific_arm':'coarse_branch','experiment_id':'NCM-174/175'}])
        ledger.setdefault('optional_pacing',[]).extend({'from':second,'to':j} for j in future)
        save(ledger_path,ledger)
        for record in r['new_jobs']:
            detail=live(record['job_id']);record['held_resource_audit']=detail['raw']
            if detail['JobState']!='PENDING':raise ValueError('New job escaped hold')
            if record['role']=='all_metric_comparison' and 'gres/gpu' in detail['raw']:raise ValueError('Scorer requested GPU')
        r['graph_verified']=True;save(path,r)
        # Existing phases keep every own scientific dependency. Every later
        # lane allocation also waits directly on the diagnostic retry/skip node.
        for j in future:
            if r['before_future'][str(j)].get('Reason')!='JobHeldUser':run(['scontrol','--clusters=htc','release',str(j)])
        for j in pending_cpu:
            if r['before_pending_cpu'][str(j)].get('Reason')!='JobHeldUser':run(['scontrol','--clusters=htc','release',str(j)])
        for j in [first,second,scorer]:run(['scontrol','--clusters=htc','release',str(j)])
        r.update(released=True,new_gpu_jobs=[first,second],cpu_scoring_job=scorer,release_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save(path,r)
    print(json.dumps({'released':True,'gpu_jobs':[first,second],'cpu_score':scorer,'insert_before':r['insert_before']}))


if __name__=='__main__':main()
