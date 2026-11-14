#!/usr/bin/env python3
"""Register/apply the user's replication deferral without model interruption."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/seed82_focus_20261112'
COMMON=ROOT/'campaign-status/no_ada_20261111'
POLICY=ROOT/'experiment-manifests/seed82_focus_execution_v1.json'
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def run(args):
    return subprocess.check_output(args,cwd=ROOT,text=True).strip()


def read(path):
    return json.loads(Path(path).read_text())


def save(path,data):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def check_no_seed83():
    artifacts=[]
    for reg in [ROOT/'campaign-status/principled_start_20261110/model_registration.json',
                COMMON/'model_registration.json',
                ROOT/'campaign-status/contrastive_only_20261111/model_registration.json']:
        for sequences in read(reg)['arms'].values():
            for eid in sequences['83']:
                for name in ['resume.pt','training_samples.jsonl','training_epoch_means.jsonl','result.json']:
                    p=ROOT/'artifacts'/eid/name
                    if p.exists() and p.stat().st_size:
                        artifacts.append(str(p))
    queue=run(['squeue','--clusters=htc','-h','-u','glandau','-o','%i|%j|%Z'])
    jobs=[line for line in queue.splitlines() if line.endswith('|'+str(ROOT)) and '_s83_' in line]
    if jobs or artifacts:
        raise ValueError('Unexpected seed83 state requires scoped inspection:'+json.dumps({'jobs':jobs,'artifacts':artifacts}))
    return {'queued_or_running_seed83_jobs':jobs,'fitted_seed83_artifacts':artifacts}


def main():
    OUT.mkdir(exist_ok=True)
    import dispatch_ada_ablation_v2 as previous
    previous.verify_extra()
    subprocess.run([sys.executable,'-m','unittest','tests.test_no_ada_dispatch',
                    'tests.test_seed82_focus'],cwd=ROOT,check=True)
    state=check_no_seed83()
    files=['scripts/dispatch_seed82_focus.py','scripts/activate_seed82_focus.py',
           'submit-jobs/seed82_focus_route.sbatch','tests/test_seed82_focus.py',
           'scripts/dispatch_no_ada.py','scripts/dispatch_ada_ablation_v2.py']
    sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    if POLICY.exists():
        if read(POLICY)['sources']!=sources:
            raise ValueError('Previously registered focus sources changed')
    else:
        save(POLICY,{'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'user_authorization':'2026-11-12: Do not run seed83 replication yet; focus on improving NCM against T5.',
            'allowed_training_seeds':[82],'deferred_training_seeds':[83],
            'resume_replication_requires_explicit_user_instruction':True,
            'seed82_budgets_gates_and_controls_changed':False,
            'scientific_manifests_and_registered_sources_modified':False,
            'replication_and_final_test_prerequisites_waived':False,
            'confirmation_automation':False,'final_test_access':False,
            'maximum_GPU_jobs':4,'maximum_ablation_GPU_jobs':1,'sources':sources,
            'policy':'Continue exact registered seed82 stages/resumes; at terminal seed82 full endpoint or failed stage do not start seed83. Reject any non82 model submission. Preserve seed83 registrations/history as deferred, not completed or failed.'})
    save(OUT/'preflight.json',{'status':'PASSED','tests_passed':5,
        'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**state,
        'model_updates':0,'confirmation_opened':False})
    receipt_path=OUT/'routing_adoption.json'
    if receipt_path.exists():
        if read(receipt_path)['status']!='APPLIED_VERIFIED':
            raise ValueError('Inspect incomplete adoption receipt')
        subprocess.run([sys.executable,'scripts/dispatch_seed82_focus.py'],cwd=ROOT,check=True)
        return
    with (COMMON/'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        check_no_seed83()
        records=[]
        for folder in [ROOT/'campaign-status/principled_start_20261110',COMMON]:
            for path in folder.glob('lane_*.json'):
                ledger=read(path)
                if not ledger['jobs']:
                    continue
                prior=ledger['jobs'][-1]
                if ledger.get('processed_job_id')==prior['job_id']:
                    continue
                cid=prior['controller_job_id']
                details=run(['scontrol','--clusters=htc','show','job',str(cid),'-o'])
                if ('JobState=PENDING ' not in details or 'RunTime=00:00:00 ' not in details
                        or 'UserId=glandau(' not in details
                        or 'Command='+str(ROOT/'submit-jobs/ada_ablation_dispatch_v2.sbatch')+' ' not in details):
                    raise ValueError('CPU continuation active/changed; retry after it finishes')
                dependency=f'Dependency=afterany:{prior["job_id"]}'
                if dependency not in details:
                    # Slurm clears satisfied dependencies. Accept only an exact
                    # registered unused CPU callback whose parent is terminal.
                    import dispatch_no_ada as base
                    state_name,_=base.account(prior['job_id'])
                    if 'Dependency=(null)' not in details or state_name not in base.TERMINAL:
                        raise ValueError('Callback dependency/parent mismatch')
                records.append({'ledger_path':str(path),'model_job':prior['job_id'],
                                'old_controller':cid,'old_details':details})
        if not records or len(records)>4:
            raise ValueError('Unexpected active GPU graph')
        save(OUT/'routing_prelaunch.json',{'records':records})
        held=[]
        try:
            for r in records:
                run(['scontrol','--clusters=htc','hold',str(r['old_controller'])])
                held.append(r['old_controller'])
                details=run(['scontrol','--clusters=htc','show','job',str(r['old_controller']),'-o'])
                if 'JobState=PENDING ' not in details or 'RunTime=00:00:00 ' not in details:
                    raise ValueError('CPU callback raced during adoption')
        except Exception:
            for cid in held:
                subprocess.run(['scontrol','--clusters=htc','release',str(cid)],cwd=ROOT)
            raise
        for r in records:
            cmd=['sbatch','--clusters=htc','--hold','--parsable',
                 '--dependency=afterany:'+str(r['model_job']),
                 '--job-name=PNT_seed82_route','submit-jobs/seed82_focus_route.sbatch']
            r['new_controller']=int(run(cmd).split(';')[0])
        receipt={'status':'HELD_REPLACEMENTS_REGISTERED',
            'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'records':records,'model_jobs_cancelled':0,'seed83_jobs_cancelled':0,
            'seed83_deferral_verified':True,'scientific_sources_changed':False,
            'seed82_budgets_changed':False,'confirmation_opened':False}
        save(receipt_path,receipt)
        for r in records:
            path=Path(r['ledger_path']);ledger=read(path)
            ledger['jobs'][-1]['pre_seed82_focus_controller']=r['old_controller']
            ledger['jobs'][-1]['controller_job_id']=r['new_controller']
            ledger['deferred_training_seeds']=[83]
            ledger['focus_policy']=str(POLICY)
            save(path,ledger)
        for r in records:
            run(['scancel','--clusters=htc',str(r['old_controller'])])
        receipt['status']='APPLIED_VERIFIED'
        save(receipt_path,receipt)
        for r in records:
            run(['scontrol','--clusters=htc','release',str(r['new_controller'])])
    subprocess.run([sys.executable,'scripts/dispatch_seed82_focus.py'],cwd=ROOT,check=True)
    print(json.dumps({'status':'APPLIED_VERIFIED','allowed_training_seeds':[82],
        'deferred_training_seeds':[83],'model_jobs_cancelled':0,
        'replacement_CPU_callbacks':[r['new_controller'] for r in records]}))


if __name__=='__main__':
    main()
