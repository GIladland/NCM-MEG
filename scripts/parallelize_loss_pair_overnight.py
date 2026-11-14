#!/usr/bin/env python3
"""Remove cross-arm pacing while preserving every registered scientific edge."""
import datetime
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def state(job):
    try:
        raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
        return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}
    except subprocess.CalledProcessError:
        raw=run(['sacct','--clusters=htc','-j',str(job),'-n','-X','-P',
                 '--format=JobIDRaw,State,Elapsed'])
        rows=[line.split('|') for line in raw.splitlines() if line.startswith(str(job)+'|')]
        if len(rows)!=1 or rows[0][1]!='COMPLETED':raise ValueError('unknown or unsuccessful archived job')
        return {'JobId':str(job),'JobState':'COMPLETED','RunTime':rows[0][2],'raw':raw}


def main():
    import hashlib
    source=ROOT/'campaign-status/soft_prefix_loss_pair_v1/submission_20261101.json'
    output=ROOT/'campaign-status/soft_prefix_loss_pair_v1/two_lane_overnight_20261102.json'
    if output.exists():raise FileExistsError(output)
    registration=json.loads(source.read_text())
    for eid,digest in registration['manifest_sha256'].items():
        if hashlib.sha256((ROOT/f'experiment-manifests/{eid}.json').read_bytes()).hexdigest()!=digest:
            raise ValueError('scientific manifest changed')
    before={str(row['job_id']):state(row['job_id']) for row in registration['jobs']}
    pending=[row for row in registration['jobs'] if before[str(row['job_id'])]['JobState']=='PENDING']
    if any(before[str(row['job_id'])]['RunTime']!='00:00:00' for row in pending):
        raise ValueError('pending writer has already run')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'authorization':'2026-11-02 user requests overnight execution, including margin+content',
             'scientific_change':False,'campaign_cap':4,
             'lane_policy':'content full + context + soft-prefix margin + soft-prefix margin/content',
             'before':before,'after':{},'released':False,'final_test_opened':False}
    def save():
        output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    save()
    ids=','.join(str(row['job_id']) for row in pending)
    run(['scontrol','--clusters=htc','hold',ids])
    by_key={row['key']:row['job_id'] for row in registration['jobs']}
    for row in pending:
        own=[dep for dep in row['dependencies'] if dep['kind']=='afterok']
        if len(own)!=1:raise ValueError('pending phase lacks unique own-arm edge')
        dependency='afterok:'+str(by_key[own[0]['step']])
        run(['scontrol','--clusters=htc','update',f'JobId={row["job_id"]}',f'Dependency={dependency}'])
        receipt['after'][str(row['job_id'])]=state(row['job_id']);save()
    run(['scontrol','--clusters=htc','release',ids])
    receipt['released']=True;save()
    print(json.dumps({'updated':len(pending),'released':True,'receipt':str(output)}))


if __name__=='__main__':main()
