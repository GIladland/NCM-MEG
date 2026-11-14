#!/usr/bin/env python3
"""Bounded CPU-only allocation housekeeping for two exact capacity continuations."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def main():
    p=argparse.ArgumentParser();p.add_argument('--iterations',type=int,default=1);p.add_argument('--interval-seconds',type=int,default=600);a=p.parse_args()
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM') or not 1<=a.iterations<=6 or a.interval_seconds<60:raise ValueError('bounded ARC-only housekeeping')
    out=ROOT/'campaign-status/capacity_checkpoint_cadence_v1';registration=json.loads((out/'allocation_watch_registration.json').read_text())
    if digest(__file__)!=registration['source_sha256']:raise ValueError('allocation watcher changed')
    for _ in range(a.iterations):
        config=json.loads((ROOT/'campaign-status/overnight_20261102/supervision/active_config.json').read_text());events=[];done=0
        for eid,policy in registration['experiments'].items():
            if digest(ROOT/f'experiment-manifests/{eid}.json')!=policy['manifest_sha256']:raise ValueError('scientific manifest changed')
            result=ROOT/'artifacts'/eid/'result.json'
            if result.exists() and json.loads(result.read_text()).get('status') in {'PASSED_FITTED','COMPLETED_FAILED_GATE'}:
                done+=1;continue
            specs=[s for s in config['jobs'] if s['experiment_id']==eid]
            if len(specs)!=1 or specs[0]['target']!=5000:raise ValueError('wrong capacity lineage')
            job=specs[0]['job_id'];raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o']);state=dict(re.findall(r'(\S+?)=(\S+)',raw))
            if state['JobState']!='PENDING' or state['Priority']=='0':continue
            changes=[]
            if state['Partition']!='short':changes.append('Partition=short')
            if state['TimeMin'] in {'N/A','00:00:00'}:changes.append('TimeMin=60')
            if state['TimeLimit'] in {'12:00:00','1-00:00:00'}:changes.append('TimeLimit='+policy['maximum_walltime'])
            if changes:
                run(['scontrol','--clusters=htc','update',f'JobId={job}',*changes]);events.append({'job_id':job,'experiment_id':eid,'resource_only_changes':changes})
        record={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'events':events,
                'completed_capacity_endpoints':done,'scientific_updates_budgets_gates_changed':False,'new_gpu_jobs_created':0,'final_test_opened':False}
        temporary=out/'allocation_watch_latest.tmp.json';temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(out/'allocation_watch_latest.json')
        print(json.dumps(record),flush=True)
        if done==2:return
        if _+1<a.iterations:time.sleep(a.interval_seconds)
if __name__=='__main__':main()
