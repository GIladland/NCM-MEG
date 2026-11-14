#!/usr/bin/env python3
"""Register a single replacement GPU lane and bounded recovery before release."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from daytime_lexical_bn import CAMPAIGN,read,dump,sha
from supervise_registered_overnight import job_states,checkpoint_cursor


def run(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def live(job):
    return dict(re.findall(r'(\S+?)=(\S+)',run(['scontrol','--clusters=htc','show','job',str(job),'-o'])))


def queue():
    return [line.split('|') for line in run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T']).splitlines() if len(line.split('|'))==3 and line.split('|')[0].isdigit()]


def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    out=ROOT/f'campaign-status/{CAMPAIGN}';path=out/'jobs.json'
    if path.exists():raise FileExistsError('preserve prior submission')
    proof=read(out/'preflight.json')
    if proof['status']!='PASSED' or proof['scientific_source']!=sha(ROOT/'scripts/daytime_lexical_bn.py'):raise ValueError('full source/data/integration preflight required')
    for eid,h in proof['manifest_sha256'].items():
        if sha(ROOT/f'experiment-manifests/{eid}.json')!=h:raise ValueError('manifest changed after preflight')
    if shutil.disk_usage(ROOT).free<28*1024**3:raise ValueError('insufficient bounded checkpoint headroom')
    base=ROOT/'campaign-status/overnight_20261102';config_path=base/'supervision/active_config.json'
    config=read(config_path)
    latest=read(base/'supervision/latest.json')
    if latest.get('supervisor_error') or any(e.get('action') not in {'SCIENTIFIC_FAILED_GATE_PRESERVED_NO_RETRY'} for e in latest.get('events',[])):
        raise ValueError('existing controller needs review before handoff')
    states=job_states([s['job_id'] for s in config['jobs']])
    if any(s['state'] in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL','FAILED','OUT_OF_MEMORY'} for s in states.values()):
        raise ValueError('resolve current lineage interruption before handoff')
    combined=[s for s in config['jobs'] if s['experiment_id']=='NCM-135' and s['phase']=='full']
    running=[s for s in combined if states[s['job_id']]['state']=='RUNNING']
    if len(running)>1:raise ValueError('duplicate current combined writer')
    completed=[s for s in combined if states[s['job_id']]['state']=='COMPLETED']
    boundary=running[0] if running else max(completed,key=lambda s:s['target'])
    future=sorted([s for s in combined if s['target']>boundary['target']],key=lambda s:s['target'])
    if not future or any(states[s['job_id']]['state']!='PENDING' for s in future):raise ValueError('completed-segment insertion boundary changed')
    r={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'submission_source_sha256':sha(__file__),'preflight_sha256':sha(out/'preflight.json'),
        'boundary':boundary,'original_pending_combined':{str(s['job_id']):live(s['job_id']) for s in future},
        'campaign_gpu_cap':4,'active_gpu_writers_interrupted':False,'jobs':[],'cpu_jobs':[],
        'optional_pacing':[],'released':False,'final_test_opened':False,'lane_gpu_order':[boundary['job_id']]}
    def save():dump(path,r)
    save()
    for s in future:run(['scontrol','--clusters=htc','hold',str(s['job_id'])])
    rows=queue();controller=lambda name:bool(re.match(r'^NCM_.*_supervisor_\d+$',name))
    pending=[int(j) for j,n,s in rows if controller(n) and s=='PENDING']
    for j in pending:run(['scontrol','--clusters=htc','hold',str(j)])
    rows=queue();current=[int(j) for j,n,s in rows if controller(n) and s in {'RUNNING','COMPLETING'}]
    if len(current)>1:raise ValueError('multiple recovery controllers')
    r['held_pending_supervisors']=pending;r['stopped_cpu_controller_only']=current;save()
    if current:
        run(['scancel','--clusters=htc',str(current[0])])
        for _ in range(15):
            if not any(int(j)==current[0] for j,n,s in queue()):break
            time.sleep(1)
        else:raise ValueError('old controller still active')
    with (base/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=read(config_path);dump(out/'supervision_before.json',config)
        monitor=read(base/'monitor_config.json');dump(out/'monitor_before.json',monitor)
        if sha(ROOT/'scripts/supervise_registered_overnight.py')!=config['source_sha256']:raise ValueError('existing recovery source changed')
        extension=read(ROOT/'experiment-manifests/NCM-160.json');initial=Path(extension['artifact_root'])
        if initial.exists():raise FileExistsError('extension output already exists')
        source=Path(extension['extension']['parent_checkpoint'])
        cursor=checkpoint_cursor(source,extension['parent_manifest_sha256'],60000,'updates')
        if cursor['update']!=60000 or sha(source)!=extension['extension']['parent_checkpoint_sha256']:raise ValueError('wrong initial exact state')
        initial.mkdir();os.link(source,initial/'resume.pt')
        dump(initial/'SEGMENT_060000.json',{'status':'SEGMENT_COMPLETE','experiment_id':'NCM-160','updates_completed':60000,
            'manifest_sha256':sha(ROOT/'experiment-manifests/NCM-160.json'),'parent_manifest_sha256':extension['parent_manifest_sha256'],
            'parent_checkpoint_sha256':extension['extension']['parent_checkpoint_sha256'],'cursor':cursor,
            'classification':'Exact continuation handoff; original state/header accepted only at60000; next save binds continuation identity.'})
        r['initial_full_state_cursor']=cursor;save()
        def submit(args):return int(run(['sbatch','--clusters=htc','--parsable','--hold',*args]).split(';')[0])
        def cpu(name,dep,command,scientific=None,wall='00:30:00'):
            args=['--partition=short,interactive','--account=engs-pnpl','--qos=standard','--cpus-per-task=1','--mem=8G',
                '--exclude=htc-g010','--time='+wall,'--job-name='+name,'--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err']
            if dep:args.append('--dependency='+dep)
            wrap=f'cd {ROOT} && export PYTHONPATH={ROOT}:{ROOT}/scripts PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 && exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {command}'
            job=submit([*args,'--wrap='+wrap]);record={'job_id':job,'name':name,'dependency':dep}
            if scientific:record.update(scientific);r['jobs'].append(record)
            else:r['cpu_jobs'].append(record)
            save();return job
        previous=boundary['job_id'];previous_arm='combined';own={};stages={};new_gpu=[];lane_arm={previous:'combined'}
        def edge(src,dest):
            if not any(e=={'from':src,'to':dest} for e in r['optional_pacing']):r['optional_pacing'].append({'from':src,'to':dest})
        def train(eid,target):
            nonlocal previous,previous_arm
            m=read(ROOT/f'experiment-manifests/{eid}.json');number=int(eid.split('-')[1]);arm='extension' if number==160 else 'masked'
            prereq=own.get(eid)
            if eid in {'NCM-164','NCM-165','NCM-166'} and prereq is None:prereq=stages.get(f'NCM-{number-1}')
            # A prefix barrier keeps the lane serial even when a negative gate
            # cancels several future arm nodes and optional edges become afterany.
            deps=sorted(set(r['lane_gpu_order']+([prereq] if prereq else [])))
            phase='full' if eid in {'NCM-160','NCM-166'} else m['wandb']['phase']
            env={'NCM_DAY_MODE':'train','NCM_DAY_ID':eid,'NCM_DAY_END_UPDATE':str(target)}
            wall='00:45:00' if phase=='smoke' else '06:00:00' if phase=='full' else '12:00:00'
            job=submit(['--job-name='+eid.replace('-','')+'_'+str(target),'--time='+wall,
                '--dependency=afterok:'+':'.join(map(str,deps)),'--export=ALL,'+','.join(k+'='+v for k,v in env.items()),'submit-jobs/daytime_lexical_bn.sbatch'])
            for prior in r['lane_gpu_order']:
                if lane_arm[prior]!=arm:edge(prior,job)
            r['jobs'].append({'job_id':job,'kind':'training','scientific_arm':arm,'experiment_id':eid,'target':target,'phase':phase,
                'environment':env,'manifest_sha256':sha(ROOT/f'experiment-manifests/{eid}.json'),'dependency_sources':deps})
            previous=job;previous_arm=arm;own[eid]=job;stages[eid]=job;new_gpu.append(job);lane_arm[job]=arm;r['lane_gpu_order'].append(job);save();return job
        def rank(family,update):
            nonlocal previous,previous_arm
            parent='NCM-160' if family=='extension' else 'NCM-166';eid='NCM-162' if family=='extension' else 'NCM-168'
            arm='extension' if family=='extension' else 'masked'
            sealed=cpu(parent.replace('-','')+'_seal'+str(update),'afterok:'+str(previous),
                f'scripts/daytime_lexical_bn.py seal --family {family} --update {update} --source-job {previous}',
                {'kind':'snapshot','scientific_arm':arm,'experiment_id':parent,'target':update})
            env={'NCM_DAY_MODE':'rank','NCM_DAY_FAMILY':family,'NCM_DAY_END_UPDATE':str(update)}
            sources=sorted(set([sealed]+r['lane_gpu_order']))
            job=submit(['--job-name='+eid.replace('-','')+'_rank'+str(update),'--time=04:00:00','--dependency=afterok:'+':'.join(map(str,sources)),
                '--export=ALL,'+','.join(k+'='+v for k,v in env.items()),'submit-jobs/daytime_lexical_bn.sbatch'])
            r['jobs'].append({'job_id':job,'kind':'ranking','scientific_arm':arm,'experiment_id':eid,'target':update,'phase':'frozen_decoding_snapshots',
                'environment':env,'manifest_sha256':sha(ROOT/f'experiment-manifests/{eid}.json'),'dependency_sources':sources})
            for prior in r['lane_gpu_order']:
                if lane_arm[prior]!=arm:edge(prior,job)
            previous=job;previous_arm=arm;new_gpu.append(job);lane_arm[job]=arm;r['lane_gpu_order'].append(job);save()
        def old_combined():
            nonlocal previous,previous_arm
            if not future:return
            s=future.pop(0);d=live(s['job_id'])
            if d['JobState']!='PENDING':raise ValueError('do not touch an active original full writer')
            old=re.sub(r'\([^)]*\)','',d['Dependency']);parts=[] if old in {'','(null)'} else old.split(',')
            parts.append('afterok:'+':'.join(map(str,r['lane_gpu_order'])));dep=','.join(dict.fromkeys(parts))
            run(['scontrol','--clusters=htc','update',f'JobId={s["job_id"]}',f'Dependency={dep}'])
            for prior in r['lane_gpu_order']:
                if lane_arm[prior]!='combined':edge(prior,s['job_id'])
            r.setdefault('existing_combined_after',{})[str(s['job_id'])]=live(s['job_id'])
            previous=s['job_id'];previous_arm='combined';lane_arm[previous]='combined';r['lane_gpu_order'].append(previous);save()
        train('NCM-160',65000)
        train('NCM-163',2);train('NCM-164',5000)
        train('NCM-160',70000);rank('extension',70000)
        train('NCM-165',10000);train('NCM-166',5000)
        train('NCM-160',75000)
        train('NCM-160',80000);rank('extension',80000)
        old_combined()
        for target in range(10000,60001,5000):
            train('NCM-166',target)
            if target in (30000,60000):rank('masked',target)
            old_combined()
        while future:old_combined()
        for i,job in enumerate(r['lane_gpu_order'][1:],start=1):
            d=live(job)
            if d['JobState']!='PENDING' or d['Priority']!='0':raise ValueError('new lane allocation not held')
            present=set(map(int,re.findall(r':(\d+)',d['Dependency'])))
            required={j for j in r['lane_gpu_order'][:i] if live(j)['JobState'] in {'PENDING','RUNNING','COMPLETING'}}
            if not required<=present:raise ValueError('incomplete serial prefix barrier')
        r['four_lane_prefix_barriers_verified']=True;save()
        # The graph has one predecessor for every allocation on this lane;
        # existing MOTH, decoder and margin lanes remain unchanged.
        known={(s['experiment_id'],s['target']) for s in config['jobs']}
        for j in r['jobs']:
            if j['kind']!='training':continue
            key=(j['experiment_id'],j['target'])
            if key in known:raise ValueError('duplicate scientific allocation')
            known.add(key)
            config['jobs'].append({'experiment_id':j['experiment_id'],'phase':j['phase'],'job_id':j['job_id'],
                'target':j['target'],'target_kind':'updates','completion_updates':j['target'],'attempts':[],
                'manifest_sha256':j['manifest_sha256'],'launcher':'submit-jobs/daytime_lexical_bn.sbatch','environment':j['environment'],
                'preflight':['scripts/daytime_lexical_bn.py','validate','--manifest',f'experiment-manifests/{j["experiment_id"]}.json']})
        extras=[j['job_id'] for j in r['jobs'] if j['kind']!='training']
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+extras))
        config['day_lexical_bn_registration']=str(path);dump(config_path,config)
        monitor['job_ids']=sorted(set(monitor['job_ids']+[j['job_id'] for j in r['jobs']]))
        monitor['arms']['content_words']['segments'].append(['NCM-160','held_full_400_epoch_*.json'])
        monitor['arms']['masked_bn_content']={'run_id':'ncm166-masked-bn-content-s82','segments':[['NCM-166','held_full_400_epoch_*.json']]}
        dump(base/'monitor_config.json',monitor)
        pending.sort()
        if pending:
            run(['scontrol','--clusters=htc','update',f'JobId={pending[0]}','Dependency='])
        last_super=pending[-1] if pending else None
        metrics=[int(j) for j,n,s in queue() if re.match(r'^NCM_.*_metrics_\d+$',n)]
        last_metric=max(metrics) if metrics else None
        for kind,last in [('supervisor',last_super),('metrics',last_metric)]:
            for i in range(8):
                cmd=('scripts/supervise_registered_overnight.py --config campaign-status/overnight_20261102/supervisor_config.json --output-dir campaign-status/overnight_20261102/supervision --execute-recoveries' if kind=='supervisor' else
                     'scripts/monitor_registered_campaign.py --config campaign-status/overnight_20261102/monitor_config.json --output-dir campaign-status/overnight_20261102/observations')
                last=cpu(f'NCM_lexical_bn_{kind}_{i:02d}',('afterany:'+str(last)) if last else '',cmd+' --iterations 6 --interval-seconds 600',wall='01:00:00')
        dump(out/'supervision_handoff.json',{'new_exact_recovery_segments':19,'controller_source_unchanged':True,'no_gate_bypass':True,'final_test_opened':False})
        r['pending_original_full_segments_preserved']=r['original_pending_combined'];r['single_lane_gpu_order']=r['lane_gpu_order'];save()
    release=[j['job_id'] for j in r['jobs']]+[j['job_id'] for j in r['cpu_jobs']]+pending+[int(j) for j in r['original_pending_combined']]
    for j in release:run(['scontrol','--clusters=htc','release',str(j)])
    r.update(released=True,released_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    print(json.dumps({'released':True,'new_training_segments':19,'frozen_rank_jobs':4,'snapshots':4,'original_active_writer_preserved':boundary,'receipt':str(path)}),flush=True)


if __name__=='__main__':main()
