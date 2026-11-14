#!/usr/bin/env python3
"""Register a bounded serial CPU observation array after hybrid activation."""
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts')]
from submit_joint_lexical import run, save
from validate_clean_direct import sha

OUT = ROOT / 'campaign-status/ordered_prefix_20261108/full_activation_20261108'


def main():
    path = OUT / 'observation_registration.json'
    if path.exists():
        raise FileExistsError('Preserve existing observation registration')
    execution = json.loads((OUT / 'execution.json').read_text())
    if not execution['released']:
        raise ValueError('Hybrid execution not yet released')
    now = datetime.datetime.now(datetime.timezone.utc)
    record = {'registered_at_utc': now.isoformat(),
        'authorization': 'User requests overnight progress and results tomorrow for hybrid semantic/temporal arms.',
        'expires_at_utc': (now + datetime.timedelta(hours=24)).isoformat(),
        'source_sha256': sha(ROOT / 'scripts/observe_ordered_prefix_full.py'),
        'windows': 24, 'observations_per_window': 6, 'interval_seconds': 600,
        'simultaneous_windows': 1, 'resources': {'cpus': 1, 'memory_GiB': 2, 'gpus': 0},
        'model_generation': False, 'scheduler_mutation': False, 'final_test_opened': False}
    save(path, record)
    command = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--partition=short,interactive',
        '--account=engs-pnpl', '--qos=standard', '--array=0-23%1', '--cpus-per-task=1',
        '--mem=2G', '--time=01:10:00', '--job-name=ordered_observe',
        '--output=submit-jobs/ordered_observe-%A_%a.out', '--error=submit-jobs/ordered_observe-%A_%a.err',
        '--wrap=cd /data/engs-pnpl/glandau/BrainNCM && python scripts/observe_ordered_prefix_full.py']
    job = int(run(command).split(';')[0])
    record['job_id'] = job
    record['held_state'] = run(['scontrol', '--clusters=htc', 'show', 'job', str(job), '-o'])
    if 'gres/gpu' in record['held_state']:
        raise ValueError('Unexpected GPU requested by observer')
    save(path, record)
    run(['scontrol', '--clusters=htc', 'release', str(job)])
    record['released'] = True
    save(path, record)
    print(json.dumps({'status': 'OBSERVATIONS_RELEASED', 'job_id': job, 'expires_at_utc': record['expires_at_utc']}))


if __name__ == '__main__':
    main()
