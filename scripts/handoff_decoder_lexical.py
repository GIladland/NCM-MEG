#!/usr/bin/env python3
"""Register new stages with the existing exact-recovery controller under its lock."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from supervise_registered_overnight import atomic


def main():
    p=argparse.ArgumentParser();p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC project required')
    receipt=json.loads(a.receipt.read_text())
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=receipt['handoff_source_sha256']:raise ValueError('handoff source changed')
    root=ROOT/'campaign-status/overnight_20261102'
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=root/'supervision/active_config.json'
        config=json.loads((path if path.exists() else root/'supervisor_config.json').read_text())
        if hashlib.sha256((ROOT/'scripts/supervise_registered_overnight.py').read_bytes()).hexdigest()!=config['source_sha256']:
            raise ValueError('original supervisor source changed')
        atomic(a.receipt.parent/'supervision_before.json',config)
        known={(s['experiment_id'],s['target']) for s in config['jobs']}
        for job in receipt['jobs']:
            if (job['experiment_id'],job['target']) in known:raise ValueError('duplicate recovery lineage')
            eid=job['experiment_id'];manifest=ROOT/f'experiment-manifests/{eid}.json'
            if hashlib.sha256(manifest.read_bytes()).hexdigest()!=job['manifest_sha256']:raise ValueError('manifest changed')
            config['jobs'].append({'experiment_id':eid,'phase':job['phase'],'job_id':job['job_id'],
                'target':job['target'],'target_kind':'updates','completion_updates':job['target'],'attempts':[],
                'manifest_sha256':job['manifest_sha256'],'launcher':'submit-jobs/decoder_lexical.sbatch',
                'environment':job['environment'],'preflight':['scripts/validate_decoder_lexical.py','--manifest',f'experiment-manifests/{eid}.json']})
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+[9237676,9226395,9234594]))
        config['decoder_word_registration']=str(a.receipt);atomic(path,config)
        monitor_path=root/'monitor_config.json';monitor=json.loads(monitor_path.read_text())
        monitor['job_ids']=sorted(set(monitor['job_ids']+[j['job_id'] for j in receipt['jobs']]+[9237676]))
        for key,eid,run in [('decoder_words','NCM-145','ncm145-decoder-word-supervision-s82'),
                            ('frozen_decoder_words','NCM-149','ncm149-frozen-decoder-word-supervision-s82')]:
            monitor['arms'][key]={'run_id':run,'segments':[[eid,'held_full_400_epoch_*.json']]}
        atomic(monitor_path,monitor)
        atomic(a.receipt.parent/'supervision_handoff_completed.json',{'status':'COMPLETED','new_exact_recovery_stages':len(receipt['jobs']),
            'original_controller_source_changed':False,'final_test_opened':False})


if __name__=='__main__':main()
