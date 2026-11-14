#!/usr/bin/env python3
"""Put clean decoding/loss work before unstarted legacy work on the same GPU lane."""
import argparse
import datetime
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import OUT,registration
from submit_joint_lexical import live,run,save
from supervise_registered_overnight import replace_dependency
from start_ncm204_early_transition import graph
from validate_clean_direct import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args()
    registration();ops=OUT/'clean_first_resource_lane';plan=ops/'registration.json'
    ledger=json.loads((OUT/'execution.json').read_text())
    tail=next(e['job_id'] for e in reversed(ledger['new_jobs']) if e['experiment_id']=='NCM-200')
    if not a.apply:
        if plan.exists():raise FileExistsError('Clean-first plan exists')
        active=live(9243398)
        if active['JobState']=='PENDING':raise ValueError('The pacing predecessor must already be running or terminal')
        before={j:live(j) for j in [9291368,9243399]}
        if any(d['JobState']!='PENDING' or d['RunTime']!='00:00:00' for d in before.values()):raise ValueError('Never alter a begun job')
        coarse=replace_dependency(before[9291368]['Dependency'],9243401,9243398)
        if coarse==before[9291368]['Dependency'] or '9274900' not in coarse:raise ValueError('Clean completed204 parent pacing edge was lost')
        legacy=re.sub(r'\([^)]*\)','',before[9243399]['Dependency'])+',afterany:'+str(tail)
        save(plan,{'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'source_sha256':sha(__file__),'scientific_registration_sha256':sha(OUT/'registration.json'),
            'authorization':'Current request prioritizes uncontaminated coarse-code/loss repeats. Reorder only the future GPU lane; preserve all active writers, scientific prerequisites and optimizer/wall budgets.',
            'active_or_terminal_legacy_predecessor':active,'before':before,
            'dependencies':{'9291368':coarse,'9243399':legacy},'full200_terminal':tail,
            'clean_coarse_parent_remains_completed_NCM204_60000':True,'scientific_changes':0,
            'resource_order':'current16655000 -> clean206 -> clean200 -> remaining16660000 -> legacy168',
            'final_test_opened':False})
        print(json.dumps({'status':'REGISTERED','pending_jobs':[9291368,9243399],
            'new_resource_order':'clean206/200 before remaining unstarted legacy166/168','scientific_changes':0}));return
    receipt=ops/'execution.json'
    if receipt.exists():raise FileExistsError('Clean-first pacing already attempted')
    reg=json.loads(plan.read_text())
    if reg['source_sha256']!=sha(__file__) or reg['scientific_registration_sha256']!=sha(OUT/'registration.json'):raise ValueError('Pacing registration changed')
    for key,before in reg['before'].items():
        d=live(int(key))
        if d['JobState']!='PENDING' or d['RunTime']!='00:00:00':raise ValueError('Never modify a begun job')
        for field in ['Command','TimeLimit','Features','Partition','NumCPUs','MinMemoryNode','JobName']:
            if d[field]!=before[field]:raise ValueError('Resource/scientific operand changed')
    d={'source_registration_sha256':sha(plan),'released':False,'scientific_changes':0,'active_jobs_modified':0,'final_test_opened':False}
    save(receipt,d)
    for jid in reg['dependencies']:run(['scontrol','--clusters=htc','hold',jid])
    for jid,dependency in reg['dependencies'].items():
        if live(int(jid))['JobState']!='PENDING':raise ValueError('Pending-only hold failed')
        run(['scontrol','--clusters=htc','update','JobId='+jid,'Dependency='+dependency])
    proof=graph()
    if proof['maximum_gpu_antichain']>4 or any(int(j) in ancestors for j,ancestors in proof['order'].items()):raise ValueError('Invalid GPU graph or cycle')
    d['graph_held']=proof;d['after']={j:live(int(j)) for j in reg['dependencies']};save(receipt,d)
    for j in reg['dependencies']:run(['scontrol','--clusters=htc','release',j])
    d['released']=True;save(receipt,d)
    print(json.dumps({'status':'RELEASED_CLEAN_FIRST_RESOURCE_ORDER','maximum_gpu_antichain':proof['maximum_gpu_antichain'],
        'scientific_changes':0,'active_jobs_modified':0}))


if __name__=='__main__':main()
