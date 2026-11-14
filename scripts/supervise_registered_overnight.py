#!/usr/bin/env python3
"""Bounded exact-state recovery for registered, independent overnight lanes."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import pickletools
import re
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
INFRASTRUCTURE_STATES = {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');temp.replace(path)


def checkpoint_cursor(path, expected_manifest, target, target_kind):
    """Inspect scalar pickle opcodes without executing or loading model data."""
    with zipfile.ZipFile(path) as archive:
        names=[name for name in archive.namelist() if name.endswith('/data.pkl')]
        if len(names)!=1:raise ValueError('checkpoint lacks unique metadata archive')
        raw=archive.read(names[0])
    ops=list(pickletools.genops(raw))
    required={'optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng','order','cursor'}
    words={arg for op,arg,_ in ops if op.name in {'BINUNICODE','SHORT_BINUNICODE'}}
    if not required<=words:raise ValueError('checkpoint lacks complete optimization state')
    found={}
    literal={'BINUNICODE','SHORT_BINUNICODE','BININT','BININT1','BININT2','LONG1','LONG4'}
    for index,(op,arg,_) in enumerate(ops):
        if op.name not in {'BINUNICODE','SHORT_BINUNICODE'} or arg not in {'manifest_sha256','update','epoch','cursor'} or arg in found:
            continue
        # Memoization opcodes may separate a dictionary key from its scalar.
        for nxt,value,_ in ops[index+1:index+5]:
            if nxt.name in literal:
                found[arg]=value;break
    if found.get('manifest_sha256')!=expected_manifest:raise ValueError('wrong checkpoint manifest')
    if not isinstance(found.get('update'),int) or not isinstance(found.get('epoch'),int):
        raise ValueError('missing scalar optimization cursor')
    key='update' if target_kind=='updates' else 'epoch'
    if not 0<=found[key]<=target:raise ValueError('cursor beyond registered endpoint')
    return found


def replace_dependency(value, old, new):
    clean=re.sub(r'\([^)]*\)','',value)
    return re.sub(r'(?<=:)'+re.escape(str(old))+r'(?=[:,]|$)',str(new),clean)


def run(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def live_job(job):
    raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}


def job_states(ids):
    raw=run(['sacct','--clusters=htc','-n','-X','-P','-j',','.join(map(str,ids)),
             '--format=JobIDRaw,State,ExitCode'])
    return {int(v[0]):{'state':v[1].split()[0].rstrip('+'),'exit_code':v[2]}
            for line in raw.splitlines() if len(v:=line.split('|'))>=3 and v[0].isdigit()}


def endpoint_exists(spec, manifest_hash):
    root=ROOT/'artifacts'/spec['experiment_id']
    names=['result.json']
    if spec['phase']=='full' and spec['target_kind']=='updates':
        names.append(f'SEGMENT_{spec["target"]:06d}.json')
    elif spec['phase']=='full':
        names.append(f'SEGMENT_EPOCH_{spec["target"]:03d}.json')
    for name in names:
        path=root/name
        if not path.is_file():continue
        result=json.loads(path.read_text())
        if result.get('manifest_sha256')!=manifest_hash:continue
        allowed={'SMOKE_PASSED','PASSED_FITTED','SEGMENT_COMPLETE',
                 'COMPLETED_EXPLORATORY','COMPLETED_HISTORICAL_DIAGNOSTIC'}
        if result.get('status') not in allowed:continue
        keys=['updates_completed','update'] if spec['target_kind']=='updates' else ['epoch','epoch_cursor']
        if any(result.get(key)==spec['target'] for key in keys):return str(path)
    return None


def rewire_successors(config, old, new):
    changed=[]
    states=job_states([s['job_id'] for s in config['jobs']]+config.get('extra_dependency_jobs',[]))
    for jid,state in states.items():
        if state['state']!='PENDING':continue
        live=live_job(jid);dep=live.get('Dependency','')
        replacement=replace_dependency(dep,old,new)
        if replacement==re.sub(r'\([^)]*\)','',dep):continue
        run(['scontrol','--clusters=htc','update',f'JobId={jid}',f'Dependency={replacement}'])
        changed.append({'job_id':jid,'before':dep,'after':replacement})
    return changed


def inspect_and_recover(config, receipts, execute):
    states=job_states([spec['job_id'] for spec in config['jobs']])
    events=[]
    for spec in config['jobs']:
        current=states.get(spec['job_id'],{})
        state=current.get('state','UNKNOWN')
        result_path=ROOT/'artifacts'/spec['experiment_id']/'result.json'
        if result_path.exists():
            result=json.loads(result_path.read_text())
            if result.get('status')=='COMPLETED_FAILED_GATE':
                events.append({'job_id':spec['job_id'],'state':state,
                               'action':'SCIENTIFIC_FAILED_GATE_PRESERVED_NO_RETRY'})
                continue
        if state not in INFRASTRUCTURE_STATES:
            if state in {'FAILED','OUT_OF_MEMORY','CANCELLED'}:
                events.append({'job_id':spec['job_id'],'state':state,'action':'ALERT_ONLY_NO_SCIENTIFIC_RETRY'})
            continue
        end_time=os.environ.get('SLURM_JOB_END_TIME')
        if execute and end_time and float(end_time)-time.time()<900:
            events.append({'job_id':spec['job_id'],'state':state,
                           'action':'DEFER_RECOVERY_TO_NEXT_CPU_CHUNK_LOW_WALLTIME'})
            continue
        if len(spec.get('attempts',[]))>=config['max_exact_retries']:
            events.append({'job_id':spec['job_id'],'state':state,'action':'RETRY_LIMIT_REACHED'})
            continue
        manifest=ROOT/'experiment-manifests'/f'{spec["experiment_id"]}.json'
        if digest(manifest)!=spec['manifest_sha256']:raise ValueError('registered manifest drift')
        marker=endpoint_exists(spec,spec['manifest_sha256'])
        if marker:
            events.append({'job_id':spec['job_id'],'state':state,'action':'ENDPOINT_EXISTS_NEEDS_EDGE_REVIEW','marker':marker})
            continue
        # A later running writer would make exact recovery a duplicate.
        if any(other['job_id']!=spec['job_id'] and other['experiment_id']==spec['experiment_id']
               and states.get(other['job_id'],{}).get('state')=='RUNNING' for other in config['jobs']):
            raise ValueError('another writer for the artifact root is running')
        path=ROOT/'artifacts'/spec['experiment_id']/'resume.pt'
        cursor=checkpoint_cursor(path,spec['manifest_sha256'],spec['target'],spec['target_kind'])
        if cursor['update']>=spec['completion_updates']:
            events.append({'job_id':spec['job_id'],'state':state,
                           'action':'ENDPOINT_CURSOR_REACHED_NEEDS_COMPLETION_REVIEW'})
            continue
        event={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'old_job_id':spec['job_id'],'state':state,'experiment_id':spec['experiment_id'],
               'target':spec['target'],'cursor':cursor,'action':'EXACT_RECOVERY_READY',
               'scientific_change':False,'wandb_identity_changed':False,'final_test_opened':False}
        if not execute:
            events.append(event);continue
        # Source/data/scientific gate preflight repeats before submission.
        event['preflight_output']=run([sys.executable,*spec['preflight']])
        stat=path.stat();event['checkpoint_sha256']=digest(path)
        after=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('checkpoint changed while sealing recovery')
        event_path=receipts/f'{spec["experiment_id"]}_{spec["job_id"]}_recovery.json'
        if event_path.exists():raise FileExistsError('unfinished recovery receipt requires review')
        atomic(event_path,event)
        env=','.join(k+'='+v for k,v in spec['environment'].items())
        job=int(run(['sbatch','--clusters=htc','--hold','--parsable','--time=12:00:00',
                     '--job-name='+spec['experiment_id'].replace('-','')+'_exact_recovery',
                     '--export=ALL,'+env,spec['launcher']]).split(';')[0])
        event['new_job_id']=job;atomic(event_path,event)
        event['rewired_successors']=rewire_successors(config,spec['job_id'],job)
        spec.setdefault('attempts',[]).append(spec['job_id']);spec['job_id']=job
        event['action']='EXACT_RECOVERY_REGISTERED_HELD';atomic(event_path,event)
        # Persist the new identity before releasing any writer.
        atomic(receipts/'active_config.json',config)
        run(['scontrol','--clusters=htc','release',str(job)])
        event['action']='EXACT_RECOVERY_RELEASED';atomic(event_path,event)
        events.append(event)
    return events,states


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--execute-recoveries',action='store_true')
    parser.add_argument('--iterations',type=int,default=1)
    parser.add_argument('--interval-seconds',type=int,default=600)
    args=parser.parse_args()
    if not 1<=args.iterations<=66 or args.interval_seconds<60:raise ValueError('unbounded monitor')
    if args.execute_recoveries and ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):
        raise ValueError('mutating supervision requires registered ARC project')
    if args.execute_recoveries:
        import fcntl
        lock=args.config.parent.joinpath('supervisor.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=args.output_dir/'active_config.json'
    config=json.loads((path if path.exists() else args.config).read_text())
    if digest(Path(__file__))!=config['source_sha256']:
        raise ValueError('supervisor implementation differs from registered source')
    session_stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    for iteration in range(args.iterations):
        try:
            events,states=inspect_and_recover(config,args.output_dir,args.execute_recoveries)
            observation={'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         'events':events,'states':states,'campaign_gpu_cap':4,'final_test_opened':False}
        except Exception as error:
            observation={'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         'supervisor_error':repr(error),'action':'FAIL_CLOSED_REVIEW_REQUIRED'}
        atomic(args.output_dir/f'observation_{session_stamp}_{iteration:03d}.json',observation)
        atomic(args.output_dir/'latest.json',observation)
        print(json.dumps(observation,sort_keys=True),flush=True)
        if iteration+1<args.iterations:time.sleep(args.interval_seconds)


if __name__=='__main__':main()
