#!/usr/bin/env python3
"""User-prioritized direct60k completion; pace only unstarted auxiliary work."""
import argparse
import datetime
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from submit_joint_lexical import live,run,save
from start_ncm204_early_transition import graph
from validate_clean_direct import sha
from run_clean_direct_guarded import check_registration
from supervise_registered_overnight import checkpoint_cursor
OUT=ROOT/'campaign-status/ncm204_endpoint_priority_20261107'
DIRECT=[9274897,9274898,9274899,9274900]
CAPACITY=[9291364,9291365]


def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args()
    check_registration();manifest=ROOT/'experiment-manifests/NCM-204.json';digest=sha(manifest)
    plan_path=OUT/'registration.json'
    if not a.apply:
        if plan_path.exists():raise FileExistsError('Endpoint-priority plan exists')
        direct={j:live(j) for j in DIRECT};targets={j:live(j) for j in CAPACITY}
        if not direct[9274897]['JobName'].startswith('NCM204_fast_55000'):raise ValueError('Direct chain changed')
        if any(d['JobState']!='PENDING' or d['RunTime']!='00:00:00' for d in targets.values()):
            raise ValueError('Only unstarted auxiliary jobs may be paced')
        if any(d['JobState']!='PENDING' for j,d in direct.items() if j!=9274897):raise ValueError('Direct continuation changed')
        cursor=checkpoint_cursor(ROOT/'artifacts/NCM-204/resume.pt',digest,60000,'updates')
        save(plan_path,{'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'authorization':"User: do not worry about row gates; make sure I have the new direct60k NCM204.",
            'source_sha256':sha(__file__),'direct_manifest_sha256':digest,'direct_jobs':direct,
            'auxiliary_before':targets,'saved_direct_cursor':cursor,'resource_predecessor':9274900,
            'scientific_change':False,'capacity_gate_statuses_changed':False,'direct_jobs_modified':0,
            'max_campaign_gpus':4,'final_test_opened':False})
        print(json.dumps({'status':'REGISTERED','NCM204_saved_update':cursor['update'],
            'auxiliary_jobs_to_pace':CAPACITY,'after_direct_tail':9274900,'direct_jobs_modified':0}));return
    receipt=OUT/'execution.json'
    if receipt.exists():raise FileExistsError('Endpoint priority already attempted')
    reg=json.loads(plan_path.read_text())
    if sha(__file__)!=reg['source_sha256'] or digest!=reg['direct_manifest_sha256']:raise ValueError('Priority registration changed')
    before={j:live(j) for j in CAPACITY}
    for j,d in before.items():
        if d['JobState']!='PENDING' or d['RunTime']!='00:00:00':raise ValueError('Never modify begun work')
        for key in ['Command','TimeLimit','Features','Partition','NumCPUs','MinMemoryNode','JobName']:
            if d[key]!=reg['auxiliary_before'][str(j)][key]:raise ValueError('Auxiliary operand changed: '+key)
    direct_before={j:live(j) for j in DIRECT}
    record={'before':before,'direct_before':direct_before,'released':False,
        'scientific_changes':0,'direct_jobs_modified':0,'final_test_opened':False};save(receipt,record)
    for j in CAPACITY:run(['scontrol','--clusters=htc','hold',str(j)])
    for j,d in before.items():
        if live(j)['JobState']!='PENDING':raise ValueError('Pending-only hold failed')
        dep=re.sub(r'\([^)]*\)','',d['Dependency'])
        if '?' in dep:raise ValueError('Ambiguous auxiliary OR dependency')
        new='afterany:9274900' if dep in {'','(null)'} else dep+',afterany:9274900'
        run(['scontrol','--clusters=htc','update',f'JobId={j}','Dependency='+new])
    proof=graph()
    if proof['maximum_gpu_antichain']>4 or any(int(j) in ancestors for j,ancestors in proof['order'].items()):
        raise ValueError('Invalid resource graph or cycle')
    direct_after={j:live(j) for j in DIRECT}
    for j,d in direct_after.items():
        for key in ['Command','TimeLimit','Features','Partition','NumCPUs','MinMemoryNode','Dependency']:
            if d[key]!=direct_before[j][key]:raise ValueError('Direct chain operand changed: '+key)
    record.update(after={j:live(j) for j in CAPACITY},direct_after=direct_after,graph_held=proof)
    save(receipt,record)
    for j in CAPACITY:run(['scontrol','--clusters=htc','release',str(j)])
    record['released']=True;save(receipt,record)
    print(json.dumps({'status':'NCM204_60K_PRIORITIZED','auxiliary_jobs_wait_for':9274900,
        'maximum_gpu_antichain':proof['maximum_gpu_antichain'],'direct_jobs_modified':0}))


if __name__=='__main__':main()
