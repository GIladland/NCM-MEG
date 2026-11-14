#!/usr/bin/env python3
"""Add the mixed-content lineage to the existing locked recovery/metric chains."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from supervise_registered_overnight import atomic,digest
def main():
    p=argparse.ArgumentParser();p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    r=json.loads(a.receipt.read_text())
    if digest(__file__)!=r['handoff_source_sha256']:raise ValueError('handoff changed')
    base=ROOT/'campaign-status/overnight_20261102'
    with (base/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=base/'supervision/active_config.json';config=json.loads(path.read_text())
        if digest(ROOT/'scripts/supervise_registered_overnight.py')!=config['source_sha256']:raise ValueError('existing controller changed')
        atomic(a.receipt.parent/'supervision_before.json',config)
        known={(j['experiment_id'],j['target']) for j in config['jobs']}
        for j in r['jobs']:
            if j['kind']!='training':continue
            if (j['experiment_id'],j['target']) in known:raise ValueError('duplicate recovery lineage')
            if digest(ROOT/f"experiment-manifests/{j['experiment_id']}.json")!=j['manifest_sha256']:raise ValueError('manifest changed')
            config['jobs'].append({'experiment_id':j['experiment_id'],'phase':j['phase'],'job_id':j['job_id'],
                'target':j['target'],'target_kind':'updates','completion_updates':j['target'],'attempts':[],
                'manifest_sha256':j['manifest_sha256'],'launcher':'submit-jobs/moth_content.sbatch','environment':j['environment'],
                'preflight':['scripts/validate_moth_content.py','--manifest',f"experiment-manifests/{j['experiment_id']}.json"]})
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+[j['job_id'] for j in r['jobs'] if j['kind']!='training']+[9226395]))
        config['moth_content_registration']=str(a.receipt);atomic(path,config)
        p=base/'monitor_config.json';monitor=json.loads(p.read_text())
        monitor['job_ids']=sorted(set(monitor['job_ids']+[j['job_id'] for j in r['jobs']]))
        monitor['arms']['moth_content_words']={'run_id':'ncm154-moth-content-word-s82','segments':[['NCM-154','held_full_400_epoch_*.json']]}
        atomic(p,monitor)
        atomic(a.receipt.parent/'supervision_handoff_completed.json',{'status':'COMPLETED','new_exact_recovery_stages':15,'new_frozen_ranking_jobs':2,'original_controller_changed':False,'final_test_opened':False})
if __name__=='__main__':main()
