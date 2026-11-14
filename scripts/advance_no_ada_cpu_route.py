#!/usr/bin/env python3
"""Execute an already-registered waiting CPU routing task, preserving receipts."""
import datetime
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/no_ada_20261111'


def run(args):
    return subprocess.check_output(args,cwd=ROOT,text=True).strip()


def main():
    path=OUT/'manual_CPU_route_9343072.json'
    if path.exists():
        raise FileExistsError('Already advanced; inspect receipt')
    ledger=json.loads((OUT/'lane_NAD_COMBINED.json').read_text())
    prior=ledger['jobs'][-1]
    if prior['job_id']!=9343069 or prior['controller_job_id']!=9343072:
        raise ValueError('Lane advanced; do not duplicate its callback')
    record=json.loads((ROOT/'artifacts/NCM-295/result.json').read_text())
    if record['status']!='PASSED' or record['update']!=2:
        raise ValueError('Smoke did not pass')
    detail=run(['scontrol','--clusters=htc','show','job','9343072','-o'])
    if ('JobState=PENDING ' not in detail or 'RunTime=00:00:00 ' not in detail
            or 'JobName=NAD_dispatch ' not in detail or 'UserId=glandau(' not in detail):
        raise ValueError('CPU routing already active; let it finish')
    receipt={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'unused_CPU_callback':9343072,'completed_model_job':9343069,
        'model_jobs_cancelled':0,'before_CPU_details':detail,
        'reason':'Avoid CPU queue delay for an already-passed scientific transition; original dispatcher verifies accounting/manifest/endpoint again.'}
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    run(['scancel','--clusters=htc','9343072'])
    subprocess.run(['python','scripts/dispatch_no_ada.py'],cwd=ROOT,check=True)
    receipt['status']='COMPLETED_REGISTERED_CPU_TRANSITION'
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    subprocess.run(['python','scripts/adopt_ada_ablation_v2.py'],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
