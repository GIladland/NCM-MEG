#!/usr/bin/env python3
"""Operational relocation of CPU observation only; scientific sources are intact."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from monitor_epoch30_code_corruption import OUT, verify_registration, save, run


def main():
    verify_registration()
    old = 9358738
    detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(old), '-o'])
    for expected in ('JobName=NAD_epoch30_CC10_monitor', 'NodeList=htc-g010', 'WorkDir='+str(ROOT)):
        if expected not in detail:
            raise ValueError('Unexpected monitor identity/node: '+expected)
    if (OUT / 'windows.json').exists() or (OUT / 'lane_CC10.json').exists():
        raise ValueError('Relocation assumes original preflight-only monitor')
    receipt_path = OUT / 'node_relocation.json'
    if receipt_path.exists():
        raise FileExistsError('Preserve prior relocation receipt')
    initial = OUT / 'execution_initial.json'
    if initial.exists():
        raise FileExistsError(initial)
    shutil.copy2(OUT / 'execution.json', initial)
    receipt = {'status': 'REGISTERED_BEFORE_CPU_RELOCATION', 'old_job_id': old,
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'reason': 'Allocated test child on htc-g010 in uninterruptible I/O sleep; no preflight result or scientific model update.',
        'old_scheduler_detail': detail, 'excluded_node': 'htc-g010',
        'successor_exclusion': 'Export SBATCH_EXCLUDE=htc-g010 through every monitor window.',
        'operator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'model_jobs_changed': [], 'scientific_sources_changed': False,
        'new_GPU_jobs': 0, 'confirmation_opened': False, 'final_test_opened': False}
    save(receipt_path, receipt)
    run(['scancel', '--clusters=htc', str(old)])
    cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--exclude=htc-g010',
           '--export=ALL,CC_WINDOW=0,SBATCH_EXCLUDE=htc-g010',
           'submit-jobs/epoch30_corruption_monitor.sbatch']
    job_id = int(run(cmd).split(';')[0])
    new_detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(job_id), '-o'])
    if 'ExcNodeList=htc-g010' not in new_detail or 'gres/gpu' in new_detail:
        raise ValueError('Leave new monitor held: resource verification failed')
    receipt.update(status='CPU_REPLACEMENT_REGISTERED_HELD', new_job_id=job_id, new_scheduler_detail=new_detail)
    save(receipt_path, receipt)
    run(['scontrol', '--clusters=htc', 'release', str(job_id)])
    receipt['status'] = 'CPU_MONITOR_RELOCATED_WITH_PERSISTENT_NODE_EXCLUSION'
    save(receipt_path, receipt)
    save(OUT / 'execution.json', {'status': receipt['status'], 'monitor_job_id': job_id,
        'original_monitor_job_id': old, 'new_arm_full_experiment': 'NCM-330',
        'scientific_GPU_jobs_submitted': 0, 'confirmation_opened': False, 'final_test_opened': False})
    print(json.dumps({'status':receipt['status'],'monitor_job_id':job_id,'GPU_jobs_changed':[]},indent=2))


if __name__ == '__main__':
    main()
