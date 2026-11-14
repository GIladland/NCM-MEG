#!/usr/bin/env python3
"""Adopt an explicitly pinned CPU scheduling wrapper without changing science."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from monitor_epoch30_code_corruption import OUT, run, save, verify_registration


def main():
    verify_registration()
    lane = OUT / 'lane_CC10.json'
    if lane.exists() and json.loads(lane.read_text())['jobs']:
        raise ValueError('No scientific CC10 job may have started before this CPU-only adoption')
    destination = OUT / 'explicit_nodeguard.json'
    if destination.exists():
        raise FileExistsError(destination)
    result = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_code_corruption_nodeguard'],
                            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(result.stdout)
    states = {}
    for job_id in (9358788, 9358790):
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(job_id), '-o'])
        if 'JobName=NAD_epoch30_CC10_monitor' not in detail or 'WorkDir='+str(ROOT) not in detail:
            raise ValueError('Unexpected CPU monitor identity')
        states[str(job_id)] = detail
    sources = ['scripts/monitor_epoch30_code_corruption_nodeguard.py',
               'submit-jobs/epoch30_corruption_nodeguard.sbatch',
               'scripts/adopt_code_corruption_nodeguard.py', 'tests/test_code_corruption_nodeguard.py']
    receipt = {'status': 'REGISTERED_BEFORE_CPU_ADOPTION', 'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'reason': 'SBATCH_EXCLUDE did not propagate to successor9358790; use explicit CLI/sbatch exclusions.',
        'sources': {rel: hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in sources},
        'prior_CPU_states': states, 'tests': result.stdout, 'scientific_sources_changed': False,
        'scientific_GPU_jobs_submitted': 0, 'confirmation_opened': False, 'final_test_opened': False}
    save(destination, receipt)
    shutil.copy2(OUT/'execution.json', OUT/'execution_before_explicit_nodeguard.json')
    run(['scancel', '--clusters=htc', '9358790', '9358788'])
    job_id = int(run(['sbatch', '--clusters=htc', '--hold', '--parsable', '--exclude=htc-g010',
        '--export=ALL,CC_WINDOW=1', 'submit-jobs/epoch30_corruption_nodeguard.sbatch']).split(';')[0])
    detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(job_id), '-o'])
    if 'ExcNodeList=htc-g010' not in detail or 'gres/gpu' in detail:
        raise ValueError('Leave replacement CPU monitor held: exclusion/resource failure')
    receipt.update(status='HELD_CPU_REPLACEMENT_VERIFIED', monitor_job_id=job_id, scheduler_detail=detail)
    save(destination, receipt)
    run(['scontrol', '--clusters=htc', 'release', str(job_id)])
    receipt['status'] = 'EXPLICIT_NODE_GUARD_ACTIVE'
    save(destination, receipt)
    save(OUT/'execution.json', {'status': receipt['status'], 'monitor_job_id': job_id,
         'superseded_CPU_jobs': [9358738,9358788,9358790], 'new_arm_full_experiment': 'NCM-330',
         'scientific_GPU_jobs_submitted':0, 'confirmation_opened':False, 'final_test_opened':False})
    print(json.dumps({'status':receipt['status'],'monitor_job_id':job_id,'tests':result.stdout},indent=2))


if __name__ == '__main__':
    main()
