#!/usr/bin/env python3
"""Apply a recorded CPU-only controller handoff under the existing lock."""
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
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=receipt['handoff_source_sha256']:
        raise ValueError('controller handoff source changed')
    root=ROOT/'campaign-status/overnight_20261102'
    with (root/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=root/'supervision/active_config.json'
        config=json.loads((path if path.exists() else root/'supervisor_config.json').read_text())
        if hashlib.sha256((ROOT/'scripts/supervise_registered_overnight.py').read_bytes()).hexdigest()!=config['source_sha256']:
            raise ValueError('original supervisor source changed')
        atomic(a.receipt.parent/'supervisor_config_before.json',config)
        for spec in config['jobs']:
            if spec['job_id']==9209419:
                spec.setdefault('attempts',[]).append(9209419);spec['job_id']=9234501
                spec['manual_completion_receipt']='campaign-status/overnight_20261102/prefix20_completion_recovery.json'
        extra=[receipt[k] for k in ['snapshot30000','snapshot60000','ranking30000','ranking60000']]
        config['extra_dependency_jobs']=sorted(set(config.get('extra_dependency_jobs',[])+extra))
        config['manual_handoff_registration']=str(a.receipt)
        atomic(path,config)
        monitor_path=root/'monitor_config.json';monitor=json.loads(monitor_path.read_text())
        monitor['job_ids']=sorted(set(monitor['job_ids']+extra+[9234501]))
        atomic(monitor_path,monitor)
        atomic(a.receipt.parent/'supervision_handoff_completed.json',{
            'status':'COMPLETED','new_dependency_jobs':extra,'prefix_completion_job':9234501,
            'scientific_sources_modified':False,'final_test_opened':False})


if __name__=='__main__':main()
