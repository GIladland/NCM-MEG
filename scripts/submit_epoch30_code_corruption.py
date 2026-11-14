#!/usr/bin/env python3
"""Submit one CPU monitor; it cannot launch CC10 before the registered epoch30 gate."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from monitor_epoch30_code_corruption import OUT, verify_registration, save, run


def main():
    reg = verify_registration()
    destination = OUT / 'execution.json'
    if destination.exists():
        raise FileExistsError('An epoch30 monitor is already registered')
    queue = run(['squeue', '--clusters=htc', '-h', '-u', 'glandau', '-o', '%i|%j|%Z'])
    if any('NAD_epoch30_CC10_monitor' in line for line in queue.splitlines()):
        raise ValueError('Duplicate monitor in the live queue')
    job_id = int(run(['sbatch', '--clusters=htc', '--hold', '--parsable',
        '--export=ALL,CC_WINDOW=0', 'submit-jobs/epoch30_corruption_monitor.sbatch']).split(';')[0])
    detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(job_id), '-o'])
    if 'gres/gpu' in detail or 'TresPerNode=gpu:' in detail:
        raise ValueError('Monitor unexpectedly requests a GPU; leave held')
    receipt = {'status': 'CPU_MONITOR_REGISTERED_HELD', 'monitor_job_id': job_id,
        'delay_until': reg['delay_until'], 'scientific_GPU_jobs_submitted': 0,
        'new_arm_full_experiment': reg['arms']['82'][-1], 'scheduler_detail': detail,
        'confirmation_opened': False, 'final_test_opened': False}
    save(destination, receipt)
    run(['scontrol', '--clusters=htc', 'release', str(job_id)])
    receipt['status'] = 'CPU_MONITOR_RELEASED_CC10_WAITING_FOR_EPOCH30'
    save(destination, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
