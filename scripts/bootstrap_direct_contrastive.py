#!/usr/bin/env python3
import datetime as dt,fcntl,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_direct_contrastive import read,sha
from register_code_corruption import provenance_verify
from monitor_epoch30_code_corruption import gpu_jobs,account,TERMINAL
OUT=ROOT/'campaign-status/direct_contrastive_20261115'

def run(args):return subprocess.check_output(args,cwd=ROOT,text=True,stderr=subprocess.STDOUT).strip()
def save(p,v):
    t=p.with_suffix('.tmp.json');t.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n');t.replace(p)
def detail(jid,script):
    raw=run(['scontrol','--clusters=htc','show','job',str(jid),'-o']);d=dict(x.split('=',1) for x in raw.split() if '=' in x)
    if d.get('WorkDir')!=str(ROOT) or d.get('Command')!=str(ROOT/script) or d.get('UserId','').split('(')[0]!='glandau':raise ValueError('Wrong job identity: '+raw)
    return d,raw

def main():
    run([sys.executable,'scripts/register_direct_contrastive.py'])
    registration=read(OUT/'registration.json')
    if (OUT/'adoption.json').exists():raise FileExistsError('Inspect adoption; never duplicate')
    provenance_verify(ROOT/'experiment-manifests/NCM-322.json')
    with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        bp=ROOT/'campaign-status/no_ada_20261111/lane_NAD_CONTRASTIVE.json';baseline=read(bp);b=baseline['jobs'][-1]
        cp=ROOT/'campaign-status/contrastive_code_corruption_20261115/lane_seed82.json';cc=read(cp);c=cc['jobs'][-1]
        bd,_=detail(b['job_id'],b['command'][-1]);bc,bcr=detail(b['controller_job_id'],'submit-jobs/native_only_route.sbatch')
        cd,cdr=detail(c['job_id'],'submit-jobs/native_only_model.sbatch')
        if b['experiment_id']!='NCM-322' or bd['JobState']!='RUNNING':raise ValueError('Current baseline boundary changed')
        if bc['JobState']!='PENDING' or bc['RunTime']!='00:00:00' or f'afterany:{b["job_id"]}' not in bcr:raise ValueError('Wrong baseline continuation')
        if c['experiment_id']!='NCM-342' or cd['JobState']!='PENDING' or cd['RunTime']!='00:00:00' or cd['Reason']!='JobHeldUser':raise ValueError('Corruption request not the exact unstarted held arm')
        save(OUT/'baseline_before.json',baseline);save(OUT/'corruption_before.json',cc)
        first=max(10,((b['end_update']//1387)//2+1)*2)
        gap=[e for e in range(10,first,2) if not (ROOT/f'artifacts/NCM-322/validation278_coarse12_epoch_{e:03d}.json').exists()]
        amendment={'status':'RESUME_NATIVE_AND_COARSE12_AT_NEXT_EXACT_SEGMENT','coarse_required_from_epoch':first,'intentional_coarse_gap_epochs':gap,'gap_reason':'Prior user-native-only interval; no historical backfill.','same_stable_WandB_native_and_coarse_identities':True,'training_optimizer_RNG_sampler_and_manifest_unchanged':True,'review_epoch':40,'review_update':55480,'registered_full_budget':83220,'epoch40_is_review_not_early_stop':True}
        execution={'status':'REGISTERED_BEFORE_SCHEDULER_ADOPTION','at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'user_authorization':read(ROOT/'experiment-plans/direct_contrastive_v1.json')['user_authorization'],'execution_sources':read(OUT/'transfer_registration.json')['sources'],'NCM322_manifest_sha256':sha(ROOT/'experiment-manifests/NCM-322.json'),'profile_amendment':amendment,'baseline_job_preserved':b['job_id'],'held_corruption_job':c['job_id'],'confirmation_opened':False,'final_test_opened':False}
        save(OUT/'adoption.json',execution)
        sp=ROOT/'campaign-status/sequential_20261115/state.json';old=read(sp);save(OUT/'sequential_before.json',old)
        old.update(status='BLOCKED_REQUIRES_REVIEW',superseded_by='experiment-plans/direct_contrastive_v1.json',error='User explicitly superseded sequential order; parallel DIRECT and corruption requested.')
        save(sp,old)
        for watcher in old['callbacks']:
            jid=watcher['job_id']
            if account(jid)[0] not in TERMINAL:
                detail(jid,'submit-jobs/sequential_development_watch.sbatch');run(['scancel','--clusters=htc',str(jid)])
        run(['scontrol','--clusters=htc','hold',str(b['controller_job_id'])])
        command=['sbatch','--clusters=htc','--hold','--parsable','--dependency=afterany:'+str(b['job_id']),'--job-name=PNT_contrastive_profiles_v2','submit-jobs/contrastive_profiles_v2_route.sbatch']
        newcb=int(run(command).split(';')[0]);nd,raw=detail(newcb,command[-1])
        if nd['JobState']!='PENDING' or f'afterany:{b["job_id"]}' not in raw or 'gres/gpu' in raw:raise ValueError('Leave replacement callback held')
        previous=b['controller_job_id'];b['previous_native_only_controller']=previous;b['controller_job_id']=newcb
        baseline['profile_resumption']=amendment;save(bp,baseline)
        run(['scancel','--clusters=htc',str(previous)]);run(['scontrol','--clusters=htc','release',str(newcb)])
        provenance_verify(ROOT/'experiment-manifests/NCM-342.json')
        jobs=gpu_jobs()
        if len(jobs)>4 or sum(n.startswith('NAD_') for _,n in jobs)>3:raise ValueError('Leave corruption held: resource cap exceeded')
        cc['sequential_execution']={'status':'USER_AUTHORIZED_PARALLEL_NOW','supersedes':'after NCM322 full60 only','scientific_lineage_unchanged':True};save(cp,cc)
        run(['scontrol','--clusters=htc','release',str(c['job_id'])])
        execution.update(status='PARALLEL_ADOPTION_APPLIED',replacement_baseline_controller=newcb,previous_baseline_controller=previous,corruption_released=True)
        save(OUT/'adoption.json',execution)
    dispatched=run([sys.executable,'scripts/dispatch_direct_contrastive.py']);(OUT/'initial_dispatch.txt').write_text(dispatched+'\n')
    save(OUT/'queue_after.json',{'queue':run(['squeue','--clusters=htc','--user=glandau','--format=%i|%j|%T|%M|%R'])})
    print(json.dumps(execution,indent=2))
if __name__=='__main__':main()
