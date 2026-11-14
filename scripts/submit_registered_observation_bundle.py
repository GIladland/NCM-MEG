#!/usr/bin/env python3
"""Register held CPU observation windows, verify their resources, then release."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / 'campaign-status/monitor_continue_20261104'


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    path = STATUS / 'jobs.json'
    if path.exists():
        raise RuntimeError('Submission receipt already exists; inspect instead of duplicating')
    contract = json.loads((STATUS / 'registration.json').read_text())
    for rel, expected in contract['sources'].items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Observer source changed: ' + rel)
    rows = run(['squeue', '--clusters=htc', '-u', 'glandau', '-h', '-o', '%i|%j|%T'])
    for row in rows.splitlines():
        _, name, state = row.split('|')
        if any(word in name for word in ['_supervisor_', '_metrics_', 'NCM170_', 'NCM_observe_bundle_']):
            raise RuntimeError('Existing observation worker remains queued or active: ' + row)
    receipt = {'status': 'SUBMITTING_HELD', 'registration_sha256': hashlib.sha256((STATUS / 'registration.json').read_bytes()).hexdigest(),
               'jobs': [], 'gpu_count': 0, 'scientific_sources_changed': False}

    def save():
        path.write_text(json.dumps(receipt, indent=2) + '\n')

    save()
    previous = None
    for i in range(contract['windows']):
        args = ['sbatch', '--clusters=htc', '--parsable', '--hold', '--partition=short,interactive',
                '--account=engs-pnpl', '--qos=standard', '--cpus-per-task=1', '--mem=8G', '--exclude=htc-g010',
                '--time=01:10:00', f'--job-name=NCM_observe_bundle_{i:02d}',
                '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err']
        dependency = f'afterany:{previous}' if previous else None
        if dependency:
            args.append('--dependency=' + dependency)
        command = (f'cd {ROOT} && export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 '
                   f'PYTHONPATH={ROOT}:{ROOT}/scripts && exec '
                   '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python scripts/run_registered_observation_bundle.py')
        job = int(run([*args, '--wrap=' + command]).split(';')[0])
        receipt['jobs'].append({'job_id': job, 'dependency': dependency})
        save()
        previous = job
    for job in receipt['jobs']:
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', str(job['job_id']), '-o'])
        if 'JobState=PENDING' not in detail or 'gres/gpu' in detail:
            raise RuntimeError('Held CPU resource audit failed: ' + detail)
        job['held_resource_audit'] = detail
    receipt['status'] = 'REGISTERED_HELD_VERIFIED'
    save()
    for job in receipt['jobs']:
        run(['scontrol', '--clusters=htc', 'release', str(job['job_id'])])
        job['released'] = True
        save()
    receipt['status'] = 'RELEASED'
    save()
    print(json.dumps({'status': receipt['status'], 'jobs': [j['job_id'] for j in receipt['jobs']]}))


if __name__ == '__main__':
    main()
