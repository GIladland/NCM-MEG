#!/usr/bin/env python3
"""Stop only pending mixed-content successors after an intentional failed gate."""
import datetime
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]
def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def stop_followups(eid,target,classification):
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC required')
    p=ROOT/'campaign-status/moth_content_v1/jobs.json';r=json.loads(p.read_text())
    jobs=r['jobs'];current=[i for i,j in enumerate(jobs) if j.get('experiment_id')==eid and j.get('target')==target and j.get('kind')=='training']
    if len(current)!=1:raise ValueError('current stage absent from queue receipt')
    active=ROOT/'campaign-status/overnight_20261102/supervision/active_config.json'
    specs=json.loads(active.read_text())['jobs'] if active.exists() else []
    def actual(job):
        for spec in specs:
            if job in [spec['job_id'],*spec.get('attempts',[])]:return spec['job_id']
        return job
    ids={actual(j['job_id']) for j in jobs[current[0]+1:]}
    raw=run(['sacct','--clusters=htc','-n','-X','-P','-j',','.join(map(str,ids)),'--format=JobIDRaw,State']) if ids else ''
    states={int(f[0]):f[1].split()[0] for line in raw.splitlines() if len(f:=line.split('|'))>=2 and f[0].isdigit()}
    if any(states.get(i) in {'RUNNING','COMPLETING'} for i in ids):raise ValueError('future writer already active')
    cancel=sorted(i for i in ids if states.get(i)=='PENDING')
    if cancel:run(['scancel','--clusters=htc',','.join(map(str,cancel))])
    out={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'experiment_id':eid,'classification':classification,
         'cancelled_pending_same_campaign':cancel,'scientific_gates_bypassed':False,'final_test_opened':False}
    (p.parent/f'{eid}_{target:06d}_stop.json').write_text(json.dumps(out,indent=2)+'\n');return out
