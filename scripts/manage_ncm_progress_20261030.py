#!/usr/bin/env python3
"""Reorder pending allocations into two fair lanes without changing science."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'campaign-status/sherlock_moth_indicator_v1/progress_management_20261030.json'

# Alternating already-registered segments gives the requested dataset arms
# progress without waiting for entire context/margin campaigns to terminate.
LANES={
 'margin_indicator':[9209409,9211655,9211656,9209410,9211657,9209411,
     9211658,9209412,*range(9211659,9211670)],
 'context_interleaved':[9211640,9211639,9211641,9209417,9211642,9209418,
     9211643,9209419,9211644,9209420,9211645,9209421,9211646,9209422,
     9211647,9209423,9211648,9209424,9211649,9209425,9211650,9209426,
     9211651,9211652,9211653,9211654],
}

def run(args):return subprocess.run(args,check=True,text=True,capture_output=True).stdout.strip()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def job(job_id):
    raw=run(['scontrol','--clusters=htc','show','job',str(job_id),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}

def own_predecessors():
    own={}
    receipts=['campaign-status/sherlock_moth_indicator_v1/jobs.json',
              'campaign-status/overnight_content20_v1/jobs.json']
    for receipt in receipts:
        for row in json.loads((ROOT/receipt).read_text())['jobs']:
            jid=int(row['job_id'])
            if 'dependency' in row:
                value=row['dependency']
                if value.startswith('afterok:'):own[jid]=int(value.split(':')[1])
            elif row.get('afterok') is not None:
                own[jid]=int(row['afterok'])
    # NCM-103's original failed predecessor has already been replaced by its
    # exact recovery; retain that verified state-continuation dependency.
    own[9209417]=9211639
    return own

def plan():
    own=own_predecessors();result={};seen=set()
    all_jobs={j for lane in LANES.values() for j in lane}
    for lane_name,lane in LANES.items():
        for i,jid in enumerate(lane):
            if jid in seen:raise ValueError('one job appears in both lanes')
            seen.add(jid)
            if jid==9209409:continue  # Active scientific writer stays untouched.
            scientific=own.get(jid)
            if scientific in all_jobs and scientific not in seen:
                raise ValueError('scientific prerequisite would create a cycle')
            dependencies=[]
            if scientific is not None:dependencies.append(f'afterok:{scientific}')
            pacing=lane[i-1] if i else None
            if pacing is not None and pacing!=scientific:
                dependencies.append(f'afterany:{pacing}')
            result[str(jid)]={'lane':lane_name,'scientific_afterok':scientific,
                'pacing_afterany':pacing,'new_dependency':','.join(dependencies)}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--release',action='store_true');a=p.parse_args()
    if a.release:
        r=json.loads(DEST.read_text())
        if not r.get('applied') or r.get('released'):raise ValueError('not ready for release')
        for name,digest in r['manifest_sha256'].items():
            if sha(ROOT/'experiment-manifests'/name)!=digest:raise ValueError('scientific registration changed')
        run(['scontrol','--clusters=htc','release',','.join(r['plan'])])
        r['released']=True;r['released_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        DEST.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
        print(json.dumps({'released':True,'pending_allocations_reordered':len(r['plan'])}));return
    if a.apply:
        r=json.loads(DEST.read_text())
        if r['applied']:raise ValueError('already applied')
        run(['scontrol','--clusters=htc','hold',','.join(r['plan'])])
        # Remove obsolete pacing edges while all jobs are held. Otherwise an
        # edge from a former whole-campaign wait can form a transient cycle
        # even though the complete registered replacement graph is acyclic.
        for jid,change in r['plan'].items():
            current=job(jid)
            if current['JobState']!='PENDING' or current['RunTime']!='00:00:00':
                raise ValueError('job started before dependency normalization')
            scientific=change['scientific_afterok']
            dependency=f'afterok:{scientific}' if scientific is not None else ''
            run(['scontrol','--clusters=htc','update',f'JobId={jid}',f'Dependency={dependency}'])
        for jid,change in r['plan'].items():
            before=job(jid)
            if before['JobState']!='PENDING' or before['RunTime']!='00:00:00':
                raise ValueError('job started; no running allocations may be altered')
            args=['scontrol','--clusters=htc','update',f'JobId={jid}',f"Dependency={change['new_dependency']}"]
            if jid in ['9211640','9211655']:args.append('TimeLimit=00:20:00')
            run(args)
            after=job(jid)
            for key in ['UserId','Account','QOS','Partition','NumCPUs','MinMemoryNode','TresPerNode','Features','Command','WorkDir']:
                if before.get(key)!=after.get(key):raise ValueError(f'unregistered resource change {jid} {key}')
            if after['QOS']!='standard':raise ValueError('priority QoS forbidden')
            change['after']=after
            DEST.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
        for name,digest in r['manifest_sha256'].items():
            if sha(ROOT/'experiment-manifests'/name)!=digest:raise ValueError('scientific manifest changed')
        r['applied']=True
        DEST.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
        print(json.dumps({'applied':True,'jobs':len(r['plan'])}));return
    if DEST.exists():raise FileExistsError('management registration already exists')
    changes=plan()
    for jid,change in changes.items():
        before=job(jid)
        if before['JobState']!='PENDING' or before['RunTime']!='00:00:00':
            raise ValueError(f'{jid} is not an unstarted pending allocation')
        change['before']=before
    manifest_names=[f'NCM-{n:03d}.json' for n in [99,103,104,105,106,107,*range(113,121)]]
    r={'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'user_authorization':'manage it a little bit, making sure that we get progress',
       'reason':'Replace whole-campaign pacing with alternating existing segments; permit short MOTH smoke backfill.',
       'maximum_campaign_gpu_jobs':2,'qos':'standard','lanes':LANES,'plan':changes,
       'manifest_sha256':{name:sha(ROOT/'experiment-manifests'/name) for name in manifest_names},
       'scientific_changes':False,'new_scientific_jobs':0,'applied':False,'released':False}
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'registered':True,'pending_allocations':len(changes),'lanes':LANES}))

if __name__=='__main__':main()
