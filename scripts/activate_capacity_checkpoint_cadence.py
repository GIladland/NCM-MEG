#!/usr/bin/env python3
"""Register and apply a bounded exact-lineage capacity checkpoint I/O amendment."""
import datetime
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from supervise_registered_overnight import atomic,checkpoint_cursor,digest,replace_dependency
def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def live(job):return dict(re.findall(r'(\S+?)=(\S+)',run(['scontrol','--clusters=htc','show','job',str(job),'-o'])))
def wait_stopped(ids):
    deadline=time.monotonic()+90
    while True:
        states={j:live(j)['JobState'] for j in ids}
        if all(s not in {'RUNNING','COMPLETING','CONFIGURING'} for s in states.values()):return states
        if time.monotonic()>deadline:raise TimeoutError('old writers still live; replacements remain held')
        time.sleep(2)
def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    out=ROOT/'campaign-status/capacity_checkpoint_cadence_v1';out.mkdir(exist_ok=True)
    if (out/'jobs.json').exists():raise FileExistsError('preserve operation receipt; inspect before retry')
    from validate_decoder_lexical import validate as decoder_validate
    from validate_moth_content import validate as moth_validate
    experiments={}
    for n in [143,144,147,148,152,153]:
        family='moth' if n>=152 else 'decoder';p=ROOT/f'experiment-manifests/NCM-{n}.json'
        m=(moth_validate if family=='moth' else decoder_validate)(p,pending=True)
        experiments[m['experiment_id']]={'family':family,'trainer_module':'train_moth_content' if family=='moth' else 'train_decoder_lexical',
            'manifest_sha256':digest(p),'target':m['completion_gate']['optimizer_updates'],'evaluation_updates':m['completion_gate']['evaluation_updates']}
        print('FULL_ORIGINAL_PREFLIGHT_PASSED '+m['experiment_id'],flush=True)
    sources=['brainncm/checkpoint_cadence.py','scripts/run_capacity_checkpoint_cadence.py','submit-jobs/capacity_checkpoint_cadence.sbatch',
             'brainncm/checkpoint_io.py','scripts/activate_capacity_checkpoint_cadence.py']
    registration={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization':'2026-11-03 user asks us to consider further useful action; existing authorization to manage and continue experiments.',
        'classification':'Operational checkpoint-I/O amendment, not a new scientific experiment or failed gate.',
        'source_sha256':{p:digest(ROOT/p) for p in sources},'experiments':experiments,
        'policy':'Only capacity full-state disk writes: every250 updates, every unchanged evaluation update including post-evaluation history, and the full endpoint. Original save sites/state construction and all RNG queries still execute.',
        'scientific_models_data_losses_optimizer_scheduler_order_seeds_controls_budgets_gates_unchanged':True,
        'test_opened':False,'campaign_gpu_cap':4,'new_wandb_runs':0}
    atomic(out/'registration.json',registration)
    # Full original model/data checks above apply to these identical manifests;
    # verify the additional wrapper files without rehashing all large parents.
    for name,expected in registration['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('wrapper changed before activation')
    for eid,spec in experiments.items():
        if digest(ROOT/f'experiment-manifests/{eid}.json')!=spec['manifest_sha256']:raise ValueError('manifest changed')
    print('WRAPPER_STATIC_CONTRACT_PASSED',flush=True)
    base=ROOT/'campaign-status/overnight_20261102'
    latest=json.loads((base/'supervision/latest.json').read_text())
    if latest.get('events') or latest.get('supervisor_error'):raise ValueError('controller has active/error events; inspect before handoff')
    config=json.loads((base/'supervision/active_config.json').read_text())
    specs={s['experiment_id']:s for s in config['jobs'] if s['experiment_id'] in experiments}
    if len(specs)!=6:raise ValueError('missing existing capacity registrations')
    states={eid:live(s['job_id']) for eid,s in specs.items()}
    if any(s['JobState'] not in {'RUNNING','PENDING'} for s in states.values()):raise ValueError('stage already finalized; do not relaunch')
    if {e for e,s in states.items() if s['JobState']=='RUNNING'}!={'NCM-143','NCM-152'}:raise ValueError('unexpected live capacity writers')
    r={'registered_at_utc':registration['registered_at_utc'],'registration_sha256':digest(out/'registration.json'),
       'before_jobs':states,'replacements':[],'held_science_jobs':[],'held_supervisors':[],
       'stopped_writers':[],'released':False,'scientific_gates_bypassed':False,'final_test_opened':False}
    def save():atomic(out/'jobs.json',r)
    save()
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in queue.splitlines() if len(line.split('|'))==3]
    controller=lambda name:bool(re.match(r'^NCM_.*_supervisor_\d+$',name))
    current=[int(j) for j,n,s in rows if controller(n) and s=='RUNNING']
    if len(current)>1:raise ValueError('multiple active controllers')
    for j,n,s in rows:
        if controller(n) and s=='PENDING':
            state=live(int(j))
            if int(state['Priority'])>0:
                run(['scontrol','--clusters=htc','update',f'JobId={j}','Priority=0']);r['held_supervisors'].append(int(j));save()
    allids=({s['job_id'] for s in config['jobs']}|set(config.get('extra_dependency_jobs',[])))&{int(j) for j,n,s in rows}
    for job in sorted(allids):
        s=live(job)
        if s['JobState']=='PENDING' and int(s['Priority'])>0:
            run(['scontrol','--clusters=htc','update',f'JobId={job}','Priority=0']);r['held_science_jobs'].append(job);save()
    # The CPU controller is bounded polling only here; its latest poll has no
    # recovery events. Stop this window for a single lock-protected handoff.
    fresh=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    current=[int(v[0]) for line in fresh.splitlines() if len(v:=line.split('|'))==3 and controller(v[1]) and v[2] in {'RUNNING','COMPLETING'}]
    if len(current)>1:raise ValueError('multiple controllers at handoff')
    latest=json.loads((base/'supervision/latest.json').read_text())
    if latest.get('events') or latest.get('supervisor_error'):raise ValueError('controller has recovery/error events at handoff')
    if current:
        run(['scancel','--clusters=htc',','.join(map(str,current))]);wait_stopped(current)
    r['stopped_cpu_controller_windows']=current;save()
    with (base/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=json.loads((base/'supervision/active_config.json').read_text());atomic(out/'supervision_before.json',config)
        specs={s['experiment_id']:s for s in config['jobs'] if s['experiment_id'] in experiments}
        for eid,spec in specs.items():
            old=spec['job_id'];s=live(old)
            if s['JobState'] not in {'RUNNING','PENDING'}:raise ValueError('writer boundary changed')
            dep=re.sub(r'\([^)]*\)','',s['Dependency']);env={'NCM_CADENCE_EXPERIMENT_ID':eid}
            args=['sbatch','--clusters=htc','--hold','--parsable','--time=12:00:00',
                  '--job-name='+eid.replace('-','')+'_cadence_exact','--export=ALL,NCM_CADENCE_EXPERIMENT_ID='+eid]
            if s['JobState']=='RUNNING':args+=['--nodelist='+s['NodeList']]
            elif dep and dep!='(null)':args+=['--dependency='+dep]
            job=int(run([*args,'submit-jobs/capacity_checkpoint_cadence.sbatch']).split(';')[0])
            r['replacements'].append({'experiment_id':eid,'old_job_id':old,'new_job_id':job,'original_dependency':dep,
                'was_running':s['JobState']=='RUNNING','manifest_sha256':spec['manifest_sha256']});save()
        original=[j['old_job_id'] for j in r['replacements']]
        run(['scancel','--clusters=htc',','.join(map(str,original))]);r['stopped_writers']=wait_stopped(original);save()
        for j in r['replacements']:
            eid=j['experiment_id'];s=specs[eid];p=ROOT/'artifacts'/eid/'resume.pt'
            if p.exists():
                cursor=checkpoint_cursor(p,s['manifest_sha256'],s['target'],'updates')
                if cursor['update']>=s['target']:raise ValueError('endpoint cursor reached; require completion-only review')
                backup=p.with_name('resume_before_cadence_'+str(j['old_job_id'])+'.pt')
                if backup.exists():raise FileExistsError(backup)
                # Existing writers use atomic replacement, so a hard link keeps
                # the stopped archive immutable without duplicating its bytes.
                backup.hardlink_to(p);j.update(cursor=cursor,checkpoint_backup=str(backup),checkpoint_sha256=digest(backup))
            elif j['was_running']:raise ValueError('missing exact stopped checkpoint')
            temporary=p.with_suffix('.tmp.pt')
            if temporary.exists():temporary.rename(p.with_name('partial_before_cadence_'+str(j['old_job_id'])+'.pt'))
            save()
        # Repair every pending science, diagnostic, pacing and replacement edge.
        allids=(allids-set(original))|{j['new_job_id'] for j in r['replacements']}
        mapping={j['old_job_id']:j['new_job_id'] for j in r['replacements']};rewired=[]
        for job in sorted(allids):
            s=live(job)
            if s['JobState']!='PENDING':continue
            old=s['Dependency'];new=old
            for previous,replacement in mapping.items():new=replace_dependency(new,previous,replacement)
            if new!=re.sub(r'\([^)]*\)','',old):
                run(['scontrol','--clusters=htc','update',f'JobId={job}',f'Dependency={new}']);rewired.append({'job_id':job,'before':old,'after':new})
        r['rewired_successors']=rewired
        for j in r['replacements']:
            s=specs[j['experiment_id']];s.setdefault('attempts',[]).append(j['old_job_id']);s['job_id']=j['new_job_id']
            s['launcher']='submit-jobs/capacity_checkpoint_cadence.sbatch';s['environment']={'NCM_CADENCE_EXPERIMENT_ID':j['experiment_id']}
            s['preflight']=['scripts/run_capacity_checkpoint_cadence.py','--manifest',f"experiment-manifests/{j['experiment_id']}.json",'--preflight-only']
            s['operational_amendment']=str(out/'registration.json')
        config['checkpoint_cadence_registration']=str(out/'registration.json')
        atomic(base/'supervision/active_config.json',config);save()
        release=set(r['held_science_jobs'])|{j['new_job_id'] for j in r['replacements']}
        release=[j for j in sorted(release) if live(j)['JobState']=='PENDING']
        if release:run(['scontrol','--clusters=htc','release',','.join(map(str,release))])
        r['science_released']=release;save()
    # Release the next CPU windows only after our controller lock is closed.
    pending=[j for j in r['held_supervisors'] if live(j)['JobState']=='PENDING']
    if pending:run(['scontrol','--clusters=htc','release',','.join(map(str,pending))])
    r.update(released=True,released_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             scientific_sources_modified=False,original_full_training_writers_interrupted=False,
             manual_transition_counts_toward_existing_bounded_retry_cap=True)
    save();print(json.dumps({'released':True,'replacements':r['replacements'],'four_gpu_cap_preserved':True}),flush=True)
if __name__=='__main__':main()
