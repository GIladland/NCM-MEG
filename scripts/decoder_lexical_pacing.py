#!/usr/bin/env python3
"""Stop only a new failed arm; keep unrelated scientific lineages runnable."""
import datetime
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def optional_afterany(dependency,source):
    """Change only a declared pacing source, preserving every other gate."""
    clean=re.sub(r'\([^)]*\)','',dependency);parts=[]
    for item in clean.split(','):
        fields=item.split(':');kind=fields[0];ids=fields[1:]
        if kind=='afterok' and str(source) in ids:
            keep=[v for v in ids if v!=str(source)]
            if keep:parts.append(kind+':'+':'.join(keep))
            parts.append('afterany:'+str(source))
        elif item and item!='(null)':parts.append(item)
    return ','.join(parts)


def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def stop_arm(eid,target,classification):
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC project required')
    path=ROOT/'campaign-status/decoder_lexical_v1/jobs.json';record=json.loads(path.read_text())
    number=int(eid.split('-')[1]);endpoint=149 if number>=146 else 145
    current=[j for j in record['jobs'] if j['experiment_id']==eid and j['target']==target]
    if len(current)!=1:raise ValueError('current stage is not in registered queue map')
    current=current[0]
    future=[j for j in record['jobs'] if j.get('arm_endpoint')==endpoint and
            (int(j['experiment_id'].split('-')[1])>number or (j['experiment_id']==eid and j['target']>target))]
    active_path=ROOT/'campaign-status/overnight_20261102/supervision/active_config.json'
    active=json.loads(active_path.read_text()) if active_path.exists() else {'jobs':[]}
    def actual(job):
        for spec in active['jobs']:
            if job in [spec['job_id'],*spec.get('attempts',[])]:return spec['job_id']
        return job
    ids={actual(j['job_id']) for j in future}
    states=run(['sacct','--clusters=htc','-n','-X','-P','-j',','.join(map(str,ids)),'--format=JobIDRaw,State']) if ids else ''
    state={int(f[0]):f[1].split()[0] for line in states.splitlines() if len(f:=line.split('|'))>=2 and f[0].isdigit()}
    if any(state.get(j)=='RUNNING' for j in ids):raise ValueError('future writer already running; refuse cancellation')
    cancel=sorted(j for j in ids if state.get(j)=='PENDING')
    outgoing={j['job_id'] for j in future}|{current['job_id']};repairs=[]
    # Repair only registered optional pacing edges, never scientific prerequisites.
    for edge in record['pacing_edges']:
        if edge['from_job_id'] not in outgoing:continue
        source=actual(edge['from_job_id']);dest=actual(edge['to_job_id'])
        rows=run(['squeue','--clusters=htc','-h','-j',str(dest),'-o','%T'])
        if rows!='PENDING':continue
        raw=run(['scontrol','--clusters=htc','show','job',str(dest),'-o'])
        dependency=re.search(r'\bDependency=(\S+)',raw).group(1)
        changed=optional_afterany(dependency,source)
        if changed!=re.sub(r'\([^)]*\)','',dependency):
            run(['scontrol','--clusters=htc','update',f'JobId={dest}',f'Dependency={changed}'])
            repairs.append({'job_id':dest,'before':dependency,'after':changed})
    if cancel:run(['scancel','--clusters=htc',','.join(map(str,cancel))])
    receipt={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'experiment_id':eid,
        'classification':classification,'cancelled_pending_same_arm':cancel,'pacing_repairs':repairs,
        'scientific_gates_bypassed':False,'final_test_opened':False}
    output=path.parent/f'{eid}_{target:06d}_stop.json';output.write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
