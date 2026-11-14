#!/usr/bin/env python3
"""Pending-only legacy pacing; preserve every scientific operand and active writer."""
import argparse
import datetime
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import OUT,registration
from submit_joint_lexical import live,run,save
from start_ncm204_early_transition import graph
from validate_clean_direct import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args()
    registration();ops=OUT/'pending_legacy_pacing';plan_path=ops/'registration.json'
    execution=json.loads((OUT/'execution.json').read_text())
    roots=[e['job_id'] for e in execution['new_jobs'] if e['experiment_id'] in ['NCM-191','NCM-195']]
    if roots!=[9291364,9291365] or not execution['released']:raise ValueError('Recovery roots/release changed')
    if not a.apply:
        if plan_path.exists():raise FileExistsError('Pacing plan exists')
        root_states={j:live(j) for j in roots}
        if all(d['JobState'] in {'RUNNING','COMPLETED'} for d in root_states.values()):print('NO_PACING_NEEDED');return
        selected=None
        for j in [9243398,9243399,9243401]:
            d=live(j)
            if d['JobState']=='PENDING' and d['RunTime']=='00:00:00':selected=d;break
        if selected is None:print('NO_UNSTARTED_LEGACY_SEGMENT');return
        if not selected['JobName'].startswith(('NCM166_','NCM168_')):raise ValueError('Unrecognized legacy work')
        save(plan_path,{'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'source_sha256':sha(__file__),'scientific_registration_sha256':sha(OUT/'registration.json'),
            'authorization':'Current user requests uncontaminated repeats; pending-only resource pacing preserves all active writers, direct204/205 jobs, scientific budgets and legacy operands.',
            'selected':selected,'clean_capacity_roots':roots,'root_states':root_states,
            'max_gpu_lanes':4,'scientific_parameters_or_budgets_changed':False,'final_test_opened':False})
        print(json.dumps({'status':'REGISTERED_PENDING_ONLY_PACING','job_id':selected['JobId'],
            'name':selected['JobName'],'additional_afterany':roots,'active_jobs_modified':0}));return
    receipt=ops/'execution.json'
    if receipt.exists():raise FileExistsError('Pacing already attempted')
    reg=json.loads(plan_path.read_text())
    if sha(__file__)!=reg['source_sha256'] or sha(OUT/'registration.json')!=reg['scientific_registration_sha256']:
        raise ValueError('Pacing source/scientific registration changed')
    jid=int(reg['selected']['JobId']);before=live(jid)
    if before['JobState']!='PENDING' or before['RunTime']!='00:00:00':raise ValueError('Never modify a begun job')
    for k in ['Command','TimeLimit','Features','Partition','NumCPUs','MinMemoryNode','JobName']:
        if before[k]!=reg['selected'][k]:raise ValueError('Legacy resource/science changed: '+k)
    dependency=re.sub(r'\([^)]*\)','',before['Dependency'])
    if '?' in dependency:raise ValueError('Ambiguous legacy OR dependency')
    addition='afterany:'+':'.join(map(str,roots))
    dependency=addition if dependency in {'','(null)'} else dependency+','+addition
    d={'before':before,'additional_afterany':roots,'new_dependency':dependency,'released':False,
        'scientific_changes':0,'active_jobs_modified':0,'final_test_opened':False}
    save(receipt,d)
    run(['scontrol','--clusters=htc','hold',str(jid)])
    if live(jid)['JobState']!='PENDING':raise ValueError('Legacy job began during pending-only hold')
    run(['scontrol','--clusters=htc','update',f'JobId={jid}','Dependency='+dependency])
    after=live(jid)
    for k in ['Command','TimeLimit','Features','Partition','NumCPUs','MinMemoryNode','JobName']:
        if after[k]!=before[k]:raise ValueError('Pacing changed an operand: '+k)
    proof=graph()
    if proof['maximum_gpu_antichain']>4:raise ValueError('Resource graph exceeds four GPUs')
    d['after']=after;d['graph_held']=proof;save(receipt,d)
    run(['scontrol','--clusters=htc','release',str(jid)]);d['released']=True;save(receipt,d)
    print(json.dumps({'status':'PACED_UNSTARTED_LEGACY_SEGMENT','job_id':jid,
        'clean_capacity_roots':roots,'maximum_gpu_antichain':proof['maximum_gpu_antichain'],'active_jobs_modified':0}))


if __name__=='__main__':main()
